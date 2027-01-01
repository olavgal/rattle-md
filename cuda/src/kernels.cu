// Native CUDA kernels for `CudaMdSystem`, JIT-compiled via NVRTC with simulation-specific
// compile-time constants (`BOX_*`, `INV_*`, `NCX`, `NCY`, `NCZ`, `KX/KY/KZ`, `SITES`,
// `USE_WATER_MOL`, `N_ITEMS_PAD`, `EWALD_*`, `TYPED_LJ`, `LJ_SPLINE`, `N_WATER`, `N_IONS`).
//
// Uses 3D cell lists with single-pass warp-ballot spherical-Z-bounded neighbor list building,
// coalesced row-major warp-shuffle `water_nb` for water + ions, coalesced column-major `(32,4)`
// `nb_forces` for atomic systems, dynamic shared-memory fused plane FFT up to `96x96`, and CUDA
// Graph `WHILE`/`IF` conditional loops.

#if HAVE_GRAPH_COND
extern "C" __device__ void cudaGraphSetConditional(unsigned long long handle, unsigned int value);
#endif

#if USE_U16_NLIST
typedef unsigned short nlist_t;
#else
typedef unsigned int nlist_t;
#endif

__device__ __forceinline__ float3 add3(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 sub3(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 mul3(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float dot3(float3 a, float3 b) { return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z)); }
__device__ __forceinline__ float3 cross3(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float3 mix3(float3 a, float3 b, float t) {
    return make_float3(fmaf(b.x - a.x, t, a.x), fmaf(b.y - a.y, t, a.y), fmaf(b.z - a.z, t, a.z));
}
__device__ __forceinline__ float3 min_image3(float3 d) {
    return make_float3(
        d.x - BOX_X * rintf(d.x * INV_X),
        d.y - BOX_Y * rintf(d.y * INV_Y),
        d.z - BOX_Z * rintf(d.z * INV_Z)
    );
}
__device__ __forceinline__ float3 wrap_box3(float3 p) {
    float sx = p.x * INV_X;
    float sy = p.y * INV_Y;
    float sz = p.z * INV_Z;
    return make_float3((sx - floorf(sx)) * BOX_X, (sy - floorf(sy)) * BOX_Y, (sz - floorf(sz)) * BOX_Z);
}

__device__ __forceinline__ bool is_ion(unsigned int item) {
    return N_IONS != 0u && item >= N_WATER;
}
__device__ __forceinline__ unsigned int first_atom(unsigned int item) {
    return is_ion(item) ? (SITES * N_WATER + (item - N_WATER)) : (SITES * item);
}

// =========================================================================
// Ewald short-range force polynomial (Estrin depth-4 tree) and energy Pade
// =========================================================================

// The polynomial from the last value `EC` to the first. The compiler removes the steps that `EWALD_DEG` does not use.
// A tree with a smaller depth has more operations, and it is slower on the GPU.
#define EWALD_TERM(n, c) if (EWALD_DEG == n) y = c; else if (EWALD_DEG > n) y = fmaf(y, x, c);
__device__ __forceinline__ float ewald_poly_x(float x) {
    float y = 0.0f;
    EWALD_TERM(14, EC14)
    EWALD_TERM(13, EC13)
    EWALD_TERM(12, EC12)
    EWALD_TERM(11, EC11)
    EWALD_TERM(10, EC10)
    EWALD_TERM(9, EC9)
    EWALD_TERM(8, EC8)
    EWALD_TERM(7, EC7)
    EWALD_TERM(6, EC6)
    EWALD_TERM(5, EC5)
    EWALD_TERM(4, EC4)
    EWALD_TERM(3, EC3)
    EWALD_TERM(2, EC2)
    EWALD_TERM(1, EC1)
    EWALD_TERM(0, EC0)
    return y;
}

__device__ __forceinline__ float ewald_fcorr(float v) {
#if EWALD_DEG != 0
    return ewald_poly_x(fmaf(v, EWALD_SCALE, -1.0f));
#else
    v = fminf(v, 1.0f);
    float v2 = v * v;
    float v4 = v2 * v2;
    float p01 = fmaf(0.24512704f, v, 0.7522574f);
    float p23 = fmaf(4.141027f, v, 4.1262064f);
    float p45 = fmaf(-0.31777468f, v, 2.8874264f);
    float num = fmaf(p45, v4, fmaf(p23, v2, p01));
    float q01 = fmaf(9.926963f, v, 1.0f);
    float q23 = fmaf(130.25385f, v, 45.869965f);
    float q45 = fmaf(338.7157f, v, 231.62735f);
    float den = fmaf(q45, v4, fmaf(q23, v2, q01));
    return num / den;
#endif
}

__device__ __forceinline__ float ewald_fcorr_r2(float r2, float alpha2_div16) {
#if EWALD_DEG != 0
    return ewald_poly_x(fmaf(r2, EWALD_R2_SCALE, -1.0f));
#else
    return ewald_fcorr(r2 * alpha2_div16);
#endif
}

__device__ __forceinline__ float ewald_fcorr_pade(float v) {
    v = fminf(v, 1.0f);
    float v2 = v * v;
    float v4 = v2 * v2;
    float p01 = fmaf(0.24512704f, v, 0.7522574f);
    float p23 = fmaf(4.141027f, v, 4.1262064f);
    float p45 = fmaf(-0.31777468f, v, 2.8874264f);
    float num = fmaf(p45, v4, fmaf(p23, v2, p01));
    float q01 = fmaf(9.926963f, v, 1.0f);
    float q23 = fmaf(130.25385f, v, 45.869965f);
    float q45 = fmaf(338.7157f, v, 231.62735f);
    float den = fmaf(q45, v4, fmaf(q23, v2, q01));
    return num / den;
}

__device__ __forceinline__ float ewald_ecorr(float v) {
    v = fminf(v, 1.0f);
    float num = fmaf(fmaf(fmaf(fmaf(fmaf(2.070915f, v, 18.87232f), v, 16.389282f), v, 13.685803f), v, 3.1391468f), v, 1.128379f);
    float den = fmaf(fmaf(fmaf(fmaf(fmaf(39.299145f, v, 79.675476f), v, 63.24114f), v, 29.812336f), v, 8.115295f), v, 1.0f);
    return num / den;
}

// =========================================================================
// Warp-shuffle max reduction for displacement tracking
// =========================================================================

__device__ __forceinline__ float move2(float3 a, float3 b) {
    float3 d = min_image3(sub3(a, b));
    return dot3(d, d);
}

__device__ __forceinline__ float4 check_disp(
    float3 now, float3 last, float3 ref, float site2,
    float steps_check, float move_max, const unsigned int *ls
) {
    float d = sqrtf(move2(now, ref));
    float step2 = move2(now, last);
    float prev_step = __uint_as_float(ls[28]);
    float next = steps_check * (1.1f * sqrtf(step2) + 0.2f * prev_step);
    return make_float4(fmaxf(d - move_max, 0.0f), fmaxf(d + next - move_max, 0.0f), step2, site2);
}

__device__ __forceinline__ void write_max_warp(float4 v, unsigned int *ls) {
    unsigned int mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v.x = fmaxf(v.x, __shfl_down_sync(mask, v.x, off));
        v.y = fmaxf(v.y, __shfl_down_sync(mask, v.y, off));
        v.z = fmaxf(v.z, __shfl_down_sync(mask, v.z, off));
        v.w = fmaxf(v.w, __shfl_down_sync(mask, v.w, off));
    }
    if ((threadIdx.x & 31u) == 0u) {
        unsigned int ux = __float_as_uint(v.x);
        unsigned int uy = __float_as_uint(v.y);
        unsigned int uz = __float_as_uint(v.z);
        unsigned int uw = __float_as_uint(v.w);
        if (ux) atomicMax(&ls[24], ux);
        if (uy) atomicMax(&ls[25], uy);
        if (uz) atomicMax(&ls[26], uz);
        if (uw) atomicMax(&ls[27], uw);
    }
}

// =========================================================================
// 3D Cell List + Single-Pass Warp-Ballot Spherical Neighbor List Builder
// =========================================================================

extern "C" __global__ void cell_count(
    const float4 * __restrict__ pos_q,
    unsigned int * __restrict__ cell_counts,
    uint2 * __restrict__ atom_cell_slot,
    unsigned int n_items,
    unsigned int stride,
    float center_w
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_items) return;

    unsigned int b = (stride != 1u) ? first_atom(i) : i;
    float4 p0 = pos_q[b];
    float3 p = make_float3(p0.x, p0.y, p0.z);
    if (stride != 1u && !is_ion(i)) {
        float4 p1 = pos_q[b + 1u];
        float4 p2 = pos_q[b + 2u];
        float3 d1 = min_image3(make_float3(p1.x - p.x, p1.y - p.y, p1.z - p.z));
        float3 d2 = min_image3(make_float3(p2.x - p.x, p2.y - p.y, p2.z - p.z));
        p = add3(p, mul3(add3(d1, d2), center_w));
    }
    float sx = p.x * INV_X;
    float sy = p.y * INV_Y;
    float sz = p.z * INV_Z;
    unsigned int cx = min((unsigned int)((sx - floorf(sx)) * (float)NCX), NCX - 1u);
    unsigned int cy = min((unsigned int)((sy - floorf(sy)) * (float)NCY), NCY - 1u);
    unsigned int cz = min((unsigned int)((sz - floorf(sz)) * (float)NCZ), NCZ - 1u);
    unsigned int cid = (cx * NCY + cy) * NCZ + cz;
    unsigned int slot = atomicAdd(&cell_counts[cid], 1u);
    atom_cell_slot[i] = make_uint2(cid, slot);
}

__device__ __forceinline__ unsigned int block_exclusive_scan256(unsigned int val, unsigned int *total_out) {
    __shared__ unsigned int warp_sums[8];
    unsigned int lid = threadIdx.x;
    unsigned int lane = lid & 31u;
    unsigned int warp = lid >> 5u;
    unsigned int x = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned int up = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= (unsigned int)off) x += up;
    }
    if (lane == 31u) warp_sums[warp] = x;
    __syncthreads();
    if (warp == 0u) {
        unsigned int w = (lane < 8u) ? warp_sums[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            unsigned int up = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= (unsigned int)off) w += up;
        }
        if (lane < 8u) warp_sums[lane] = w;
    }
    __syncthreads();
    unsigned int prefix = (warp > 0u) ? warp_sums[warp - 1u] : 0u;
    *total_out = warp_sums[7];
    return prefix + x - val;
}

extern "C" __global__ void cell_prefix(
    unsigned int * __restrict__ cell_counts,
    unsigned int * __restrict__ cell_offsets,
    unsigned int n_cells,
    unsigned int n_blocks,
    unsigned int mode,
    unsigned int block_base
) {
    unsigned int lid = threadIdx.x;
    unsigned int wg = blockIdx.x;
    unsigned int gid = wg * 256u + lid;
    if (mode == 0u) {
        unsigned int val = (gid < n_cells) ? cell_counts[gid] : 0u;
        unsigned int tot = 0u;
        unsigned int ex = block_exclusive_scan256(val, &tot);
        if (gid < n_cells) {
            cell_offsets[gid] = ex;
            cell_counts[gid] = 0u;
        }
        if (lid == 0u) cell_offsets[block_base + wg] = tot;
    } else if (mode == 1u) {
        unsigned int val = (lid < n_blocks) ? cell_offsets[block_base + lid] : 0u;
        unsigned int tot = 0u;
        unsigned int ex = block_exclusive_scan256(val, &tot);
        if (lid < n_blocks) cell_offsets[block_base + lid] = ex;
        if (lid == 0u) cell_offsets[n_cells] = tot;
    } else {
        unsigned int add = cell_offsets[block_base + wg];
        if (gid < n_cells) cell_offsets[gid] += add;
    }
}

extern "C" __global__ void cell_scatter(
    float4 * __restrict__ pos_q,
    float4 * __restrict__ vel_im,
    float4 * __restrict__ old_pos_vir,
    uint4 * __restrict__ atom_meta,
    float4 * __restrict__ sorted_pos_q,
    uint4 * __restrict__ sorted_meta,
    const unsigned int * __restrict__ cell_offsets,
    const uint2 * __restrict__ atom_cell_slot,
    float4 * __restrict__ list_ref,
    unsigned int n_atoms,
    unsigned int mode
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_atoms) return;
#if SORTED_LJ
    if (mode == 1u) {
        pos_q[i] = sorted_pos_q[i];
        vel_im[i] = old_pos_vir[i];
        uint4 sm = sorted_meta[i];
        atom_meta[i] = make_uint4(sm.y, sm.z, 0u, sm.x);
        return;
    }
#else
    (void)vel_im;
    (void)old_pos_vir;
    (void)mode;
#endif
    uint2 cs = atom_cell_slot[i];
    unsigned int dst = cell_offsets[cs.x] + cs.y;
    float4 pq = pos_q[i];
    float3 w = wrap_box3(make_float3(pq.x, pq.y, pq.z));
    sorted_pos_q[dst] = make_float4(w.x, w.y, w.z, pq.w);
    list_ref[dst] = make_float4(w.x, w.y, w.z, 0.0f);
    uint4 m = atom_meta[i];
#if SORTED_LJ
    old_pos_vir[dst] = vel_im[i];
    sorted_meta[dst] = make_uint4(m.w, m.x, m.y, cs.x);
#else
    sorted_meta[dst] = make_uint4(i, m.x, m.y, cs.x);
#endif
}

extern "C" __global__ void water_pack(
    const float4 * __restrict__ pos_q,
    const uint4 * __restrict__ atom_meta,
    float4 * __restrict__ sorted_pos_q,
    uint4 * __restrict__ sorted_meta,
    const unsigned int * __restrict__ cell_offsets,
    const uint2 * __restrict__ atom_cell_slot,
    unsigned int * __restrict__ ls,
    float4 * __restrict__ list_ref,
    unsigned int n_items,
    unsigned int mode,
    float center_w,
    float steps_check,
    float move_max
) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < n_items) {
        unsigned int orig_m, dst_m;
        if (mode == 0u) {
            orig_m = tid;
            uint2 cs = atom_cell_slot[orig_m];
            dst_m = cell_offsets[cs.x] + cs.y;
            sorted_meta[dst_m] = make_uint4(orig_m, 0u, orig_m, cs.x);
        } else {
            dst_m = tid;
            orig_m = sorted_meta[dst_m].x;
        }
        unsigned int io = first_atom(orig_m);
        bool ion = is_ion(orig_m);
        float4 po = pos_q[io];
        float4 p1 = ion ? make_float4(po.x, po.y, po.z, 0.0f) : pos_q[io + 1u];
        float4 p2 = ion ? make_float4(po.x, po.y, po.z, 0.0f) : pos_q[io + 2u];
        float qn = (SITES == 4u && !ion) ? pos_q[io + 3u].w : po.w;

        float3 ow = wrap_box3(make_float3(po.x, po.y, po.z));
        float3 d1 = min_image3(make_float3(p1.x - po.x, p1.y - po.y, p1.z - po.z));
        float3 d2 = min_image3(make_float3(p2.x - po.x, p2.y - po.y, p2.z - po.z));
        float3 dc = mul3(add3(d1, d2), center_w);
        float3 c = add3(ow, dc);

        unsigned int b = 4u * dst_m;
        if (mode == 1u) {
            float3 r1 = sub3(d1, dc), r2 = sub3(d2, dc);
            float site2 = fmaxf(dot3(dc, dc), fmaxf(dot3(r1, r1), dot3(r2, r2)));
            float4 prev = sorted_pos_q[b + 3u];
            float4 ref = list_ref[dst_m];
            m = check_disp(c, make_float3(prev.x, prev.y, prev.z), make_float3(ref.x, ref.y, ref.z), site2, steps_check, move_max, ls);
        } else {
            list_ref[dst_m] = make_float4(c.x, c.y, c.z, 0.0f);
        }
        sorted_pos_q[b] = make_float4(ow.x, ow.y, ow.z, qn);
        sorted_pos_q[b + 1u] = make_float4(ow.x + d1.x, ow.y + d1.y, ow.z + d1.z, p1.w);
        sorted_pos_q[b + 2u] = make_float4(ow.x + d2.x, ow.y + d2.y, ow.z + d2.z, p2.w);
        sorted_pos_q[b + 3u] = make_float4(c.x, c.y, c.z, ion ? (float)atom_meta[io].x : 0.0f);
    }
    if (mode == 1u) write_max_warp(m, ls);
}

#if !ROW_MAJOR_NLIST
__device__ __forceinline__ unsigned int scan_cell_run_1(
    unsigned int s, float3 pi, unsigned int row, int z0, int z1,
    unsigned int pos,
    const unsigned int * __restrict__ cell_offsets,
    const float4 * __restrict__ list_ref,
    nlist_t * __restrict__ nlist_idx,
    unsigned int max_nbr, float rlist_sq
) {
    unsigned int jb = cell_offsets[row + (unsigned int)z0];
    unsigned int je = cell_offsets[row + (unsigned int)z1];
    for (unsigned int j = jb; j < je; j++) {
        if (j != s) {
            float4 pj = list_ref[j];
            float3 dr = min_image3(make_float3(pi.x - pj.x, pi.y - pj.y, pi.z - pj.z));
            if (dot3(dr, dr) < rlist_sq) {
                if (pos < max_nbr) nlist_idx[(size_t)pos * (size_t)N_ITEMS_PAD + (size_t)s] = (nlist_t)j;
                pos++;
            }
        }
    }
    return pos;
}
#endif

__device__ __forceinline__ unsigned int scan_cell_run_ballot(
    unsigned int s, float3 pi, unsigned int row, int z0, int z1,
    unsigned int ly, unsigned int lanes, unsigned int sub_mask, unsigned int lt_mask,
    unsigned int pos,
    const unsigned int * __restrict__ cell_offsets,
    const float4 * __restrict__ list_ref,
    nlist_t * __restrict__ nlist_out,
    unsigned int max_nbr, float rlist_sq
) {
    unsigned int jb = cell_offsets[row + (unsigned int)z0];
    unsigned int je = cell_offsets[row + (unsigned int)z1];
    for (unsigned int j_base = jb; j_base < je; j_base += lanes) {
        unsigned int j = j_base + ly;
        bool hit = false;
        if (j < je && j != s) {
            float4 pj = list_ref[j];
            float3 dr = min_image3(make_float3(pi.x - pj.x, pi.y - pj.y, pi.z - pj.z));
            hit = dot3(dr, dr) < rlist_sq;
        }
        unsigned int mask = __ballot_sync(sub_mask, hit) & sub_mask;
        if (hit) {
            unsigned int off = pos + __popc(mask & lt_mask);
            if (off < max_nbr) {
#if ROW_MAJOR_NLIST
                nlist_out[off] = (nlist_t)j;
#else
                nlist_out[(size_t)off * (size_t)N_ITEMS_PAD + (size_t)s] = (nlist_t)j;
#endif
            }
        }
        pos += __popc(mask);
    }
    return pos;
}

// Single-pass neighbor list builder with exact spherical Z-bounds.
// Zero shared memory, zero `__syncthreads()`.
extern "C" __global__ void nlist_build(
    const uint4 * __restrict__ sorted_meta,
    const unsigned int * __restrict__ cell_offsets,
    const float4 * __restrict__ list_ref,
    unsigned int * __restrict__ nlist_count,
    nlist_t * __restrict__ nlist_idx,
    unsigned int * __restrict__ ls,
    unsigned int n_items,
    unsigned int max_nbr,
    float rlist_sq,
    unsigned int lanes_log2,
    int reach_x,
    int reach_y,
    int reach_z
) {
#if !ROW_MAJOR_NLIST && (LANES_LIST == 0u)
    (void)lanes_log2;
    unsigned int s = blockIdx.x * 128u + threadIdx.x;
    if (s >= n_items) return;
    float4 pi4 = list_ref[s];
    float3 pi = make_float3(pi4.x, pi4.y, pi4.z);
    unsigned int cid = sorted_meta[s].w;
    unsigned int pos = 0u;

    if (NCX * NCY * NCZ == 1u) {
        pos = scan_cell_run_1(s, pi, 0u, 0, 1, pos, cell_offsets, list_ref, nlist_idx, max_nbr, rlist_sq);
    } else {
        int nz = (int)NCZ;
        int cz = (int)(cid % NCZ);
        unsigned int tmp = cid / NCZ;
        int cy = (int)(tmp % NCY);
        int cx = (int)(tmp / NCY);

        for (int dx = -reach_x; dx <= reach_x; dx++) {
            int adx = (dx < 0) ? -dx : dx;
            float gx = (adx > 1) ? ((float)(adx - 1) * CELL_WX) : 0.0f;
            float rem_x = rlist_sq - gx * gx;
            if (rem_x <= 0.0f) continue;
            int tx = cx + dx;
            unsigned int nx = (unsigned int)((tx < 0) ? (tx + (int)NCX) : ((tx >= (int)NCX) ? (tx - (int)NCX) : tx));
            for (int dy = -reach_y; dy <= reach_y; dy++) {
                int ady = (dy < 0) ? -dy : dy;
                float gy = (ady > 1) ? ((float)(ady - 1) * CELL_WY) : 0.0f;
                float rem2 = rem_x - gy * gy;
                if (rem2 <= 0.0f) continue;
                int rz_col = min(reach_z, (int)ceilf(sqrtf(rem2) * INV_CELL_WZ + 1.0e-5f));
                int z0 = cz - rz_col;
                int z1 = cz + rz_col + 1;
                int ty = cy + dy;
                unsigned int ny = (unsigned int)((ty < 0) ? (ty + (int)NCY) : ((ty >= (int)NCY) ? (ty - (int)NCY) : ty));
                unsigned int row = (nx * NCY + ny) * NCZ;
                if (2 * rz_col + 1 >= nz) {
                    pos = scan_cell_run_1(s, pi, row, 0, nz, pos, cell_offsets, list_ref, nlist_idx, max_nbr, rlist_sq);
                } else {
                    pos = scan_cell_run_1(s, pi, row, max(z0, 0), min(z1, nz), pos, cell_offsets, list_ref, nlist_idx, max_nbr, rlist_sq);
                    if (z0 < 0) pos = scan_cell_run_1(s, pi, row, z0 + nz, nz, pos, cell_offsets, list_ref, nlist_idx, max_nbr, rlist_sq);
                    if (z1 > nz) pos = scan_cell_run_1(s, pi, row, 0, z1 - nz, pos, cell_offsets, list_ref, nlist_idx, max_nbr, rlist_sq);
                }
            }
        }
    }
    nlist_count[s] = min(pos, max_nbr);
    if (pos > max_nbr) atomicAdd(&ls[32], 1u);
#else
    (void)lanes_log2;
    unsigned int id = threadIdx.x;
    const unsigned int lanes = 1u << LANES_LIST;
    const unsigned int items = 128u >> LANES_LIST;
    unsigned int lx = id >> LANES_LIST;
    unsigned int ly = id & (lanes - 1u);
    unsigned int s = blockIdx.x * items + lx;
    if (s >= n_items) return;

    unsigned int lane_w = id & 31u;
    unsigned int sub_shift = lane_w & ~(lanes - 1u);
    unsigned int sub_mask = (lanes == 32u) ? 0xffffffffu : (((1u << lanes) - 1u) << sub_shift);
    unsigned int lt_mask = ((1u << ly) - 1u) << sub_shift;

    float4 pi4 = list_ref[s];
    float3 pi = make_float3(pi4.x, pi4.y, pi4.z);
    unsigned int cid = sorted_meta[s].w;
#if ROW_MAJOR_NLIST
    nlist_t *nlist_out = nlist_idx + (size_t)s * (size_t)max_nbr;
#else
    nlist_t *nlist_out = nlist_idx;
#endif
    unsigned int pos = 0u;

    if (NCX * NCY * NCZ == 1u) {
        pos = scan_cell_run_ballot(s, pi, 0u, 0, 1, ly, lanes, sub_mask, lt_mask, pos, cell_offsets, list_ref, nlist_out, max_nbr, rlist_sq);
    } else {
        int nz = (int)NCZ;
        int cz = (int)(cid % NCZ);
        unsigned int tmp = cid / NCZ;
        int cy = (int)(tmp % NCY);
        int cx = (int)(tmp / NCY);

        for (int dx = -reach_x; dx <= reach_x; dx++) {
            int adx = (dx < 0) ? -dx : dx;
            float gx = (adx > 1) ? ((float)(adx - 1) * CELL_WX) : 0.0f;
            float rem_x = rlist_sq - gx * gx;
            if (rem_x <= 0.0f) continue;
            int tx = cx + dx;
            unsigned int nx = (unsigned int)((tx < 0) ? (tx + (int)NCX) : ((tx >= (int)NCX) ? (tx - (int)NCX) : tx));
            for (int dy = -reach_y; dy <= reach_y; dy++) {
                int ady = (dy < 0) ? -dy : dy;
                float gy = (ady > 1) ? ((float)(ady - 1) * CELL_WY) : 0.0f;
                float rem2 = rem_x - gy * gy;
                if (rem2 <= 0.0f) continue;
                int rz_col = min(reach_z, (int)ceilf(sqrtf(rem2) * INV_CELL_WZ + 1.0e-5f));
                int z0 = cz - rz_col;
                int z1 = cz + rz_col + 1;
                int ty = cy + dy;
                unsigned int ny = (unsigned int)((ty < 0) ? (ty + (int)NCY) : ((ty >= (int)NCY) ? (ty - (int)NCY) : ty));
                unsigned int row = (nx * NCY + ny) * NCZ;
                if (2 * rz_col + 1 >= nz) {
                    pos = scan_cell_run_ballot(s, pi, row, 0, nz, ly, lanes, sub_mask, lt_mask, pos, cell_offsets, list_ref, nlist_out, max_nbr, rlist_sq);
                } else {
                    pos = scan_cell_run_ballot(s, pi, row, max(z0, 0), min(z1, nz), ly, lanes, sub_mask, lt_mask, pos, cell_offsets, list_ref, nlist_out, max_nbr, rlist_sq);
                    if (z0 < 0) pos = scan_cell_run_ballot(s, pi, row, z0 + nz, nz, ly, lanes, sub_mask, lt_mask, pos, cell_offsets, list_ref, nlist_out, max_nbr, rlist_sq);
                    if (z1 > nz) pos = scan_cell_run_ballot(s, pi, row, 0, z1 - nz, ly, lanes, sub_mask, lt_mask, pos, cell_offsets, list_ref, nlist_out, max_nbr, rlist_sq);
                }
            }
        }
    }

    if (ly == 0u) {
        nlist_count[s] = min(pos, max_nbr);
        if (pos > max_nbr) atomicAdd(&ls[32], 1u);
    }
#endif
}

// =========================================================================
// Sorted position sync (fused kick+drift for neutral LJ)
// =========================================================================

extern "C" __global__ void sync_sorted_pos(
    float4 * __restrict__ pos_q,
    float4 * __restrict__ vel_im,
    const float4 * __restrict__ force_pe,
    float4 * __restrict__ sorted_pos_q,
    const uint4 * __restrict__ sorted_meta,
    unsigned int * __restrict__ ls,
    const float4 * __restrict__ list_ref,
    unsigned int n_atoms,
    float steps_check,
    float move_max,
    float kick_dt,
    float drift_dt
) {
    unsigned int s = blockIdx.x * blockDim.x + threadIdx.x;
    float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (s < n_atoms) {
#if SORTED_LJ
        (void)sorted_meta;
        unsigned int orig = s;
        float4 pq = pos_q[s];
        // Without the drift in this pass, `pos_q` contains the new positions. The last step then comes from `sorted_pos_q`.
        float4 last = (drift_dt > 0.0f) ? pq : sorted_pos_q[s];
        float3 prev = make_float3(last.x, last.y, last.z);
#else
        unsigned int orig = sorted_meta[s].x;
        float4 pq = pos_q[orig];
        float4 prev4 = sorted_pos_q[s];
        float3 prev = make_float3(prev4.x, prev4.y, prev4.z);
#endif
        if (drift_dt > 0.0f) {
            float4 vi = vel_im[orig];
            float4 fi = force_pe[orig];
            float h = kick_dt * vi.w;
            float3 vn = make_float3(fmaf(fi.x, h, vi.x), fmaf(fi.y, h, vi.y), fmaf(fi.z, h, vi.z));
            vel_im[orig] = make_float4(vn.x, vn.y, vn.z, vi.w);
            float3 p = make_float3(
                pq.x - BOX_X * floorf(pq.x * INV_X),
                pq.y - BOX_Y * floorf(pq.y * INV_Y),
                pq.z - BOX_Z * floorf(pq.z * INV_Z)
            );
            pq.x = fmaf(vn.x, drift_dt, p.x);
            pq.y = fmaf(vn.y, drift_dt, p.y);
            pq.z = fmaf(vn.z, drift_dt, p.z);
            pos_q[orig] = pq;
        }
        float3 w = wrap_box3(make_float3(pq.x, pq.y, pq.z));
        float4 ref = list_ref[s];
        m = check_disp(w, prev, make_float3(ref.x, ref.y, ref.z), 0.0f, steps_check, move_max, ls);
        sorted_pos_q[s] = make_float4(w.x, w.y, w.z, pq.w);
    }
    write_max_warp(m, ls);
}

// =========================================================================
// List state and CUDA Graph conditional control
// =========================================================================

extern "C" __global__ void list_state_stream(
    unsigned int * __restrict__ ls,
    unsigned int can_rebuild,
    float site_max
) {
    bool rebuild = (can_rebuild != 0u) && (ls[25] != 0u);
    bool error = (ls[24] != 0u && !(rebuild && can_rebuild == 2u)) || sqrtf(__uint_as_float(ls[27])) > site_max;
    float cur_step = sqrtf(__uint_as_float(ls[26]));
    float prev_step = __uint_as_float(ls[28]);
    ls[28] = __float_as_uint(fmaxf(cur_step, 0.95f * prev_step));
    ls[24] = 0u; ls[25] = 0u; ls[26] = 0u; ls[27] = 0u;
    ls[33] += 1u;
    if (error) ls[31] += 1u;
    if (rebuild) ls[29] += 1u;
    ls[30] = rebuild ? 1u : 0u;
}

#if HAVE_GRAPH_COND
extern "C" __global__ void set_graph_ctrl(
    unsigned int * __restrict__ ls,
    unsigned int step_counter,
    unsigned int run_len
) {
    ls[34] = step_counter;
    ls[35] = run_len;
}

extern "C" __global__ void list_state_graph(
    unsigned int * __restrict__ ls,
    unsigned int rebuild_mode,
    unsigned int nstlist,
    float site_max,
    unsigned long long while_handle,
    unsigned long long if_handle
) {
    unsigned int step = ls[34] + 1u;
    ls[34] = step;
    unsigned int can_rebuild = (step % nstlist == 0u) ? rebuild_mode : 0u;
    bool rebuild = (can_rebuild != 0u) && (ls[25] != 0u);
    bool error = (ls[24] != 0u && !(rebuild && can_rebuild == 2u)) || sqrtf(__uint_as_float(ls[27])) > site_max;
    float cur_step = sqrtf(__uint_as_float(ls[26]));
    float prev_step = __uint_as_float(ls[28]);
    ls[28] = __float_as_uint(fmaxf(cur_step, 0.95f * prev_step));
    ls[24] = 0u; ls[25] = 0u; ls[26] = 0u; ls[27] = 0u;
    ls[33] += 1u;
    if (error) ls[31] += 1u;
    if (rebuild) ls[29] += 1u;
    ls[30] = rebuild ? 1u : 0u;

    cudaGraphSetConditional(if_handle, rebuild ? 1u : 0u);
    if (while_handle != 0ULL) {
        unsigned int rem = ls[35];
        rem = (rem > 0u) ? (rem - 1u) : 0u;
        ls[35] = rem;
        cudaGraphSetConditional(while_handle, rem > 0u ? 1u : 0u);
    }
}
#endif

// =========================================================================
// Coalesced Atomic Nonbonded Forces (block (32, 4, 1), column-major nlist)
// =========================================================================

template <bool CALC_E>
__device__ __forceinline__ void nb_forces_impl(
    float4 * __restrict__ force_pe,
    float4 * __restrict__ old_pos_vir,
    const float4 * __restrict__ sorted_pos_q,
    const uint4 * __restrict__ sorted_meta,
    const unsigned int * __restrict__ nlist_count,
    const unsigned int * __restrict__ nlist_idx,
    const float4 * __restrict__ lj_table,
    unsigned int n_atoms,
    unsigned int max_nbr,
    unsigned int flags,
    float rc2,
    float c6_in, float c12_in, float e6_in, float e12_in, float vshift_in,
    float coul_ke, float alpha, float alpha2_div16, float alpha3,
    float spline_rs2, float spline_rc, float spline_a, float spline_b
) {
#if ROW_MAJOR_NLIST
    // Small atomic systems: 8 lanes per atom, row-major coalesced loads, zero shared memory!
    unsigned int id = threadIdx.x;
    unsigned int lx = id >> 3u;
    unsigned int ly = id & 7u;
    unsigned int s = blockIdx.x * 16u + lx;
    if (s >= n_atoms) return;
    unsigned int sub_shift = (id & 31u) & ~7u;
    unsigned int sub_mask = 0xffu << sub_shift;
    bool has_coul = (flags & 1u) != 0u;

    float4 piq = sorted_pos_q[s];
    float3 pi = make_float3(piq.x, piq.y, piq.z);
    float qi_ke = piq.w * coul_ke;
    unsigned int ti = (TYPED_LJ != 0u) ? sorted_meta[s].y : 0u;
    unsigned int cnt = nlist_count[s];
    const unsigned int *nlist_row = nlist_idx + (size_t)s * (size_t)max_nbr;

    float3 fi = make_float3(0.0f, 0.0f, 0.0f);
    float pe = 0.0f;
    float vir = 0.0f;

    if (!has_coul) {
        for (unsigned int k = ly; k < cnt; k += 8u) {
            unsigned int j = nlist_row[k];
            float4 pjq = sorted_pos_q[j];
            float3 dr = min_image3(make_float3(pi.x - pjq.x, pi.y - pjq.y, pi.z - pjq.z));
            float r2 = dot3(dr, dr);
            if (r2 < rc2) {
                float inv_r2 = 1.0f / r2;
                float inv_r6 = inv_r2 * inv_r2 * inv_r2;
                float c6 = c6_in, c12 = c12_in, e6 = e6_in, e12 = e12_in, vshift = vshift_in;
                if (TYPED_LJ != 0u) {
                    float4 lj = lj_table[8u * ti + sorted_meta[j].y];
                    c6 = lj.x; c12 = lj.y;
                    e6 = lj.x * (1.0f / 6.0f);
                    e12 = lj.y * (1.0f / 12.0f);
                    vshift = lj.z;
                }
                float w = inv_r6 * fmaf(c12, inv_r6, -c6);
                float e = CALC_E ? fmaf(inv_r6, fmaf(e12, inv_r6, -e6), -vshift) : 0.0f;
                if (LJ_SPLINE == 1u && r2 >= spline_rs2) {
                    float rv = sqrtf(r2);
                    float d = rv - spline_rc;
                    w = -rv * d * fmaf(3.0f * spline_b, d, 2.0f * spline_a);
                    e = d * d * fmaf(spline_b, d, spline_a);
                }
                float fs = w * inv_r2;
                fi.x = fmaf(dr.x, fs, fi.x);
                fi.y = fmaf(dr.y, fs, fi.y);
                fi.z = fmaf(dr.z, fs, fi.z);
                if (CALC_E) { pe += e; vir += w; }
            }
        }
    } else {
        for (unsigned int k = ly; k < cnt; k += 8u) {
            unsigned int j = nlist_row[k];
            float4 pjq = sorted_pos_q[j];
            float3 dr = min_image3(make_float3(pi.x - pjq.x, pi.y - pjq.y, pi.z - pjq.z));
            float r2 = dot3(dr, dr);
            if (r2 < rc2) {
                float inv_r = rsqrtf(r2);
                float inv_r2 = inv_r * inv_r;
                float fcorr = CALC_E ? ewald_fcorr(r2 * alpha2_div16) : ewald_fcorr_r2(r2, alpha2_div16);
                float fc = fmaf(-alpha3, fcorr, inv_r * inv_r2);
                float qq = qi_ke * pjq.w;
                float fs_c = qq * fc;
                float inv_r6 = inv_r2 * inv_r2 * inv_r2;
                float c6 = c6_in, c12 = c12_in, e6 = e6_in, e12 = e12_in, vshift = vshift_in;
                if (TYPED_LJ != 0u) {
                    float4 lj = lj_table[8u * ti + sorted_meta[j].y];
                    c6 = lj.x; c12 = lj.y;
                    e6 = lj.x * (1.0f / 6.0f);
                    e12 = lj.y * (1.0f / 12.0f);
                    vshift = lj.z;
                }
                float w = inv_r6 * fmaf(c12, inv_r6, -c6);
                float fs = fs_c + w * inv_r2;
                fi.x = fmaf(dr.x, fs, fi.x);
                fi.y = fmaf(dr.y, fs, fi.y);
                fi.z = fmaf(dr.z, fs, fi.z);
                if (CALC_E) {
                    pe += qq * fmaf(-alpha, ewald_ecorr(r2 * alpha2_div16), inv_r)
                        + fmaf(inv_r6, fmaf(e12, inv_r6, -e6), -vshift);
                    vir += fs_c * r2 + w;
                }
            }
        }
    }

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        fi.x += __shfl_down_sync(sub_mask, fi.x, off);
        fi.y += __shfl_down_sync(sub_mask, fi.y, off);
        fi.z += __shfl_down_sync(sub_mask, fi.z, off);
        if (CALC_E) {
            pe += __shfl_down_sync(sub_mask, pe, off);
            vir += __shfl_down_sync(sub_mask, vir, off);
        }
    }

    if (ly == 0u) {
        unsigned int dst_i = (SORTED_LJ != 0u) ? s : sorted_meta[s].x;
        force_pe[dst_i] = make_float4(fi.x, fi.y, fi.z, CALC_E ? 0.5f * pe : 0.0f);
        if (CALC_E) {
            if ((flags & 8u) != 0u) old_pos_vir[dst_i].w += 0.5f * vir;
            else old_pos_vir[dst_i].w = 0.5f * vir;
        }
    }
#else
    (void)max_nbr;
    __shared__ float4 s_f[4][32];
    __shared__ float s_v[4][32];

    unsigned int lx = threadIdx.x;
    unsigned int ly = threadIdx.y;
    unsigned int s = blockIdx.x * 32u + lx;
    bool has_coul = (flags & 1u) != 0u;

    float3 fi = make_float3(0.0f, 0.0f, 0.0f);
    float pe = 0.0f;
    float vir = 0.0f;

    if (s < n_atoms) {
        float4 piq = sorted_pos_q[s];
        float3 pi = make_float3(piq.x, piq.y, piq.z);
        float qi_ke = piq.w * coul_ke;
        unsigned int ti = (TYPED_LJ != 0u) ? sorted_meta[s].y : 0u;
        unsigned int cnt = nlist_count[s];

        if (!has_coul) {
            for (unsigned int k = ly; k < cnt; k += 4u) {
                unsigned int j = nlist_idx[(size_t)k * (size_t)N_ITEMS_PAD + (size_t)s];
                float4 pjq = sorted_pos_q[j];
                float3 dr = min_image3(make_float3(pi.x - pjq.x, pi.y - pjq.y, pi.z - pjq.z));
                float r2 = dot3(dr, dr);
                if (r2 < rc2) {
                    float inv_r2 = 1.0f / r2;
                    float inv_r6 = inv_r2 * inv_r2 * inv_r2;
                    float c6 = c6_in, c12 = c12_in, e6 = e6_in, e12 = e12_in, vshift = vshift_in;
                    if (TYPED_LJ != 0u) {
                        float4 lj = lj_table[8u * ti + sorted_meta[j].y];
                        c6 = lj.x; c12 = lj.y;
                        e6 = lj.x * (1.0f / 6.0f);
                        e12 = lj.y * (1.0f / 12.0f);
                        vshift = lj.z;
                    }
                    float w = inv_r6 * fmaf(c12, inv_r6, -c6);
                    float e = CALC_E ? fmaf(inv_r6, fmaf(e12, inv_r6, -e6), -vshift) : 0.0f;
                    if (LJ_SPLINE == 1u && r2 >= spline_rs2) {
                        float rv = sqrtf(r2);
                        float d = rv - spline_rc;
                        w = -rv * d * fmaf(3.0f * spline_b, d, 2.0f * spline_a);
                        e = d * d * fmaf(spline_b, d, spline_a);
                    }
                    float fs = w * inv_r2;
                    fi.x = fmaf(dr.x, fs, fi.x);
                    fi.y = fmaf(dr.y, fs, fi.y);
                    fi.z = fmaf(dr.z, fs, fi.z);
                    if (CALC_E) { pe += e; vir += w; }
                }
            }
        } else {
            for (unsigned int k = ly; k < cnt; k += 4u) {
                unsigned int j = nlist_idx[(size_t)k * (size_t)N_ITEMS_PAD + (size_t)s];
                float4 pjq = sorted_pos_q[j];
                float3 dr = min_image3(make_float3(pi.x - pjq.x, pi.y - pjq.y, pi.z - pjq.z));
                float r2 = dot3(dr, dr);
                if (r2 < rc2) {
                    float inv_r = rsqrtf(r2);
                    float inv_r2 = inv_r * inv_r;
                    float fcorr = CALC_E ? ewald_fcorr(r2 * alpha2_div16) : ewald_fcorr_r2(r2, alpha2_div16);
                    float fc = fmaf(-alpha3, fcorr, inv_r * inv_r2);
                    float qq = qi_ke * pjq.w;
                    float fs_c = qq * fc;
                    float inv_r6 = inv_r2 * inv_r2 * inv_r2;
                    float c6 = c6_in, c12 = c12_in, e6 = e6_in, e12 = e12_in, vshift = vshift_in;
                    if (TYPED_LJ != 0u) {
                        float4 lj = lj_table[8u * ti + sorted_meta[j].y];
                        c6 = lj.x; c12 = lj.y;
                        e6 = lj.x * (1.0f / 6.0f);
                        e12 = lj.y * (1.0f / 12.0f);
                        vshift = lj.z;
                    }
                    float w = inv_r6 * fmaf(c12, inv_r6, -c6);
                    float fs = fs_c + w * inv_r2;
                    fi.x = fmaf(dr.x, fs, fi.x);
                    fi.y = fmaf(dr.y, fs, fi.y);
                    fi.z = fmaf(dr.z, fs, fi.z);
                    if (CALC_E) {
                        pe += qq * fmaf(-alpha, ewald_ecorr(r2 * alpha2_div16), inv_r)
                            + fmaf(inv_r6, fmaf(e12, inv_r6, -e6), -vshift);
                        vir += fs_c * r2 + w;
                    }
                }
            }
        }
    }

    s_f[ly][lx] = make_float4(fi.x, fi.y, fi.z, pe);
    if (CALC_E) s_v[ly][lx] = vir;
    __syncthreads();

    if (ly == 0u && s < n_atoms) {
        float4 f0 = s_f[0][lx];
        float4 f1 = s_f[1][lx];
        float4 f2 = s_f[2][lx];
        float4 f3 = s_f[3][lx];
        unsigned int dst_i = (SORTED_LJ != 0u) ? s : sorted_meta[s].x;
        force_pe[dst_i] = make_float4(
            f0.x + f1.x + f2.x + f3.x,
            f0.y + f1.y + f2.y + f3.y,
            f0.z + f1.z + f2.z + f3.z,
            CALC_E ? 0.5f * (f0.w + f1.w + f2.w + f3.w) : 0.0f
        );
        if (CALC_E) {
            float vtot = 0.5f * (s_v[0][lx] + s_v[1][lx] + s_v[2][lx] + s_v[3][lx]);
            if ((flags & 8u) != 0u) old_pos_vir[dst_i].w += vtot;
            else old_pos_vir[dst_i].w = vtot;
        }
    }
#endif
}

extern "C" __global__ void nb_forces_no_e(
    float4 *force_pe, float4 *old_pos_vir, const float4 *sorted_pos_q, const uint4 *sorted_meta,
    const unsigned int *nlist_count, const unsigned int *nlist_idx, const float4 *lj_table,
    unsigned int n_atoms, unsigned int max_nbr, unsigned int flags, float rc2,
    float c6, float c12, float e6, float e12, float vshift,
    float coul_ke, float alpha, float alpha2_div16, float alpha3,
    float spline_rs2, float spline_rc, float spline_a, float spline_b
) {
    nb_forces_impl<false>(
        force_pe, old_pos_vir, sorted_pos_q, sorted_meta, nlist_count, nlist_idx, lj_table,
        n_atoms, max_nbr, flags, rc2, c6, c12, e6, e12, vshift,
        coul_ke, alpha, alpha2_div16, alpha3, spline_rs2, spline_rc, spline_a, spline_b
    );
}

extern "C" __global__ void nb_forces_e(
    float4 *force_pe, float4 *old_pos_vir, const float4 *sorted_pos_q, const uint4 *sorted_meta,
    const unsigned int *nlist_count, const unsigned int *nlist_idx, const float4 *lj_table,
    unsigned int n_atoms, unsigned int max_nbr, unsigned int flags, float rc2,
    float c6, float c12, float e6, float e12, float vshift,
    float coul_ke, float alpha, float alpha2_div16, float alpha3,
    float spline_rs2, float spline_rc, float spline_a, float spline_b
) {
    nb_forces_impl<true>(
        force_pe, old_pos_vir, sorted_pos_q, sorted_meta, nlist_count, nlist_idx, lj_table,
        n_atoms, max_nbr, flags, rc2, c6, c12, e6, e12, vshift,
        coul_ke, alpha, alpha2_div16, alpha3, spline_rs2, spline_rc, spline_a, spline_b
    );
}

// =========================================================================
// Water + Ions Nonbonded Forces (row-major coalesced, warp-shuffle reduction,
// Estrin Ewald with fused r2->x scale, hoisted shift, zero smem, zero atomics!)
// =========================================================================

template <bool CALC_E>
__device__ __forceinline__ void eval_coul_checked(
    float3 dr, float qq, float rc2, float alpha, float alpha2_div16, float alpha3,
    float3 &fi, float &pe, float &vir
) {
    float r2 = dot3(dr, dr);
    if (r2 < rc2) {
        float inv_r = rsqrtf(r2);
        float inv_r2 = inv_r * inv_r;
        float fcorr = CALC_E ? ewald_fcorr(r2 * alpha2_div16) : ewald_fcorr_r2(r2, alpha2_div16);
        float fc = fmaf(-alpha3, fcorr, inv_r * inv_r2);
        float fs = qq * fc;
        fi.x = fmaf(dr.x, fs, fi.x);
        fi.y = fmaf(dr.y, fs, fi.y);
        fi.z = fmaf(dr.z, fs, fi.z);
        if (CALC_E) {
            pe += qq * fmaf(-alpha, ewald_ecorr(r2 * alpha2_div16), inv_r);
            vir += fs * r2;
        }
    }
}

template <bool CALC_E>
__device__ void ion_pair_eval(
    unsigned int bi, unsigned int bj, float3 shift,
    const float4 * __restrict__ sorted_pos_q,
    const float4 * __restrict__ lj_table,
    float rc2, float coul_ke, float alpha, float alpha2_div16, float alpha3,
    float3 &fo_i, float3 &fn_i, float3 &fh1_i, float3 &fh2_i,
    float &pe, float &vir
) {
    float4 oi = sorted_pos_q[bi];
    float4 oj = sorted_pos_q[bj];
    float4 ci = sorted_pos_q[bi + 3u];
    float4 cj = sorted_pos_q[bj + 3u];
    float3 dr = make_float3(oi.x - oj.x + shift.x, oi.y - oj.y + shift.y, oi.z - oj.z + shift.z);
    float r2 = dot3(dr, dr);
    if (r2 < rc2) {
        float4 lj = lj_table[8u * (unsigned int)ci.w + (unsigned int)cj.w];
        float inv_r2 = 1.0f / r2;
        float inv_r6 = inv_r2 * inv_r2 * inv_r2;
        float w_lj = inv_r6 * fmaf(lj.y, inv_r6, -lj.x);
        float fs = w_lj * inv_r2;
        fo_i.x = fmaf(dr.x, fs, fo_i.x);
        fo_i.y = fmaf(dr.y, fs, fo_i.y);
        fo_i.z = fmaf(dr.z, fs, fo_i.z);
        if (CALC_E) {
            pe += inv_r6 * fmaf(lj.y * (1.0f / 12.0f), inv_r6, -lj.x * (1.0f / 6.0f)) - lj.z;
            vir += w_lj;
        }
    }
    float3 mi = mix3(make_float3(oi.x, oi.y, oi.z), make_float3(ci.x, ci.y, ci.z), M_ON_LINE);
    float3 mj = mix3(make_float3(oj.x, oj.y, oj.z), make_float3(cj.x, cj.y, cj.z), M_ON_LINE);
    float4 si[3] = { make_float4(mi.x, mi.y, mi.z, oi.w), sorted_pos_q[bi + 1u], sorted_pos_q[bi + 2u] };
    float4 sj[3] = { make_float4(mj.x, mj.y, mj.z, oj.w), sorted_pos_q[bj + 1u], sorted_pos_q[bj + 2u] };
    unsigned int ni = (ci.w != 0.0f) ? 1u : 3u;
    unsigned int nj = (cj.w != 0.0f) ? 1u : 3u;
    for (unsigned int a = 0u; a < ni; a++) {
        float3 fi_s = make_float3(0.0f, 0.0f, 0.0f);
        for (unsigned int b = 0u; b < nj; b++) {
            float3 d = make_float3(si[a].x - sj[b].x + shift.x, si[a].y - sj[b].y + shift.y, si[a].z - sj[b].z + shift.z);
            eval_coul_checked<CALC_E>(d, coul_ke * si[a].w * sj[b].w, rc2, alpha, alpha2_div16, alpha3, fi_s, pe, vir);
        }
        if (a == 0u) fn_i = add3(fn_i, fi_s); else if (a == 1u) fh1_i = add3(fh1_i, fi_s); else fh2_i = add3(fh2_i, fi_s);
    }
}

// Evaluates three independent Horner polynomials in lockstep for FMA pipeline overlap.
#define EWALD_TERM3(n, c) if (EWALD_DEG == n) { y0 = c; y1 = c; y2 = c; } else if (EWALD_DEG > n) { y0 = fmaf(y0, x0, c); y1 = fmaf(y1, x1, c); y2 = fmaf(y2, x2, c); }
__device__ __forceinline__ void ewald_fcorr_r2_x3(
    float r2_0, float r2_1, float r2_2, float alpha2_div16,
    float &y0, float &y1, float &y2
) {
    if (EWALD_DEG != 0u) {
        float x0 = fmaf(r2_0, EWALD_R2_SCALE, -1.0f);
        float x1 = fmaf(r2_1, EWALD_R2_SCALE, -1.0f);
        float x2 = fmaf(r2_2, EWALD_R2_SCALE, -1.0f);
        y0 = 0.0f; y1 = 0.0f; y2 = 0.0f;
        EWALD_TERM3(14u, EC14)
        EWALD_TERM3(13u, EC13)
        EWALD_TERM3(12u, EC12)
        EWALD_TERM3(11u, EC11)
        EWALD_TERM3(10u, EC10)
        EWALD_TERM3(9u, EC9)
        EWALD_TERM3(8u, EC8)
        EWALD_TERM3(7u, EC7)
        EWALD_TERM3(6u, EC6)
        EWALD_TERM3(5u, EC5)
        EWALD_TERM3(4u, EC4)
        EWALD_TERM3(3u, EC3)
        EWALD_TERM3(2u, EC2)
        EWALD_TERM3(1u, EC1)
        EWALD_TERM3(0u, EC0)
        return;
    }
    y0 = ewald_fcorr(r2_0 * alpha2_div16);
    y1 = ewald_fcorr(r2_1 * alpha2_div16);
    y2 = ewald_fcorr(r2_2 * alpha2_div16);
}
#undef EWALD_TERM3

__device__ __forceinline__ void eval_coul_row3(
    float3 pi_s, float3 p0, float3 p1, float3 p2,
    float qq0, float qq1, float qq2,
    float rc2, float alpha2_div16, float alpha3,
    float3 &fi
) {
    float3 d0 = sub3(pi_s, p0);
    float3 d1 = sub3(pi_s, p1);
    float3 d2 = sub3(pi_s, p2);
    float r2_0 = dot3(d0, d0);
    float r2_1 = dot3(d1, d1);
    float r2_2 = dot3(d2, d2);
    float y0, y1, y2;
    ewald_fcorr_r2_x3(r2_0, r2_1, r2_2, alpha2_div16, y0, y1, y2);
    float ir0 = rsqrtf(fmaxf(r2_0, 1.0e-12f));
    float ir1 = rsqrtf(fmaxf(r2_1, 1.0e-12f));
    float ir2 = rsqrtf(fmaxf(r2_2, 1.0e-12f));
    float fs0 = (r2_0 < rc2) ? (qq0 * fmaf(-alpha3, y0, ir0 * ir0 * ir0)) : 0.0f;
    float fs1 = (r2_1 < rc2) ? (qq1 * fmaf(-alpha3, y1, ir1 * ir1 * ir1)) : 0.0f;
    float fs2 = (r2_2 < rc2) ? (qq2 * fmaf(-alpha3, y2, ir2 * ir2 * ir2)) : 0.0f;
    fi.x = fmaf(d0.x, fs0, fmaf(d1.x, fs1, fmaf(d2.x, fs2, fi.x)));
    fi.y = fmaf(d0.y, fs0, fmaf(d1.y, fs1, fmaf(d2.y, fs2, fi.y)));
    fi.z = fmaf(d0.z, fs0, fmaf(d1.z, fs1, fmaf(d2.z, fs2, fi.z)));
}

template <bool CALC_E>
__device__ __forceinline__ void water_nb_impl(
    float4 * __restrict__ force_pe,
    float4 * __restrict__ old_pos_vir,
    const float4 * __restrict__ sorted_pos_q,
    const uint4 * __restrict__ sorted_meta,
    const unsigned int * __restrict__ nlist_count,
    const nlist_t * __restrict__ nlist_idx,
    const float4 * __restrict__ lj_table,
    unsigned int n_items,
    unsigned int max_nbr,
    unsigned int flags,
    float rc2, float r2_center_max,
    float c6, float c12, float e6, float e12, float vshift,
    float qq_oo, float qq_oh, float qq_hh,
    float alpha, float alpha2_div16, float alpha3,
    unsigned int lanes_log2,
    float coul_ke
) {
    (void)lanes_log2;
    unsigned int id = threadIdx.x;
    const unsigned int lanes = 1u << LANES_WATER; // 4, 8, 16, or 32 (always fits inside 1 warp!)
    const unsigned int mols = 128u >> LANES_WATER;
    unsigned int lx = id >> LANES_WATER;
    unsigned int ly = id & (lanes - 1u);
    unsigned int s = blockIdx.x * mols + lx;
    if (s >= n_items) return;

    unsigned int lane_w = id & 31u;
    unsigned int sub_shift = lane_w & ~(lanes - 1u);
    unsigned int sub_mask = (lanes == 32u) ? 0xffffffffu : (((1u << lanes) - 1u) << sub_shift);
    bool add_vir = (flags & 8u) != 0u;

    unsigned int bi = 4u * s;
    float4 oi4 = sorted_pos_q[bi];
    float4 h1i4 = sorted_pos_q[bi + 1u];
    float4 h2i4 = sorted_pos_q[bi + 2u];
    float4 ci4 = sorted_pos_q[bi + 3u];
    float3 oi = make_float3(oi4.x, oi4.y, oi4.z);
    float3 h1i = make_float3(h1i4.x, h1i4.y, h1i4.z);
    float3 h2i = make_float3(h2i4.x, h2i4.y, h2i4.z);
    float3 ci = make_float3(ci4.x, ci4.y, ci4.z);
    float3 mi = mix3(oi, ci, M_ON_LINE);
    bool ion_i = (N_IONS != 0u) && (ci4.w != 0.0f);

    float3 fo = make_float3(0.0f, 0.0f, 0.0f);
    float3 fh1 = make_float3(0.0f, 0.0f, 0.0f);
    float3 fh2 = make_float3(0.0f, 0.0f, 0.0f);
    float3 fm = make_float3(0.0f, 0.0f, 0.0f);
    float pe = 0.0f;
    float vir = 0.0f;

    unsigned int cnt = nlist_count[s];
    const nlist_t *nlist_row = nlist_idx + (size_t)s * (size_t)max_nbr;
    for (unsigned int k = ly; k < cnt; k += lanes) {
        unsigned int mj = (unsigned int)nlist_row[k];
        unsigned int bj = 4u * mj;
        float4 cj4 = sorted_pos_q[bj + 3u];
        float3 dc = make_float3(ci.x - cj4.x, ci.y - cj4.y, ci.z - cj4.z);
        float3 shift = make_float3(
            -BOX_X * rintf(dc.x * INV_X),
            -BOX_Y * rintf(dc.y * INV_Y),
            -BOX_Z * rintf(dc.z * INV_Z)
        );
        dc = add3(dc, shift);
        float r2_c = dot3(dc, dc);
        if (r2_c >= r2_center_max) continue;

        if (N_IONS != 0u && (ion_i || cj4.w != 0.0f)) {
            ion_pair_eval<CALC_E>(
                bi, bj, shift, sorted_pos_q, lj_table, rc2, coul_ke, alpha, alpha2_div16, alpha3,
                fo, fm, fh1, fh2, pe, vir
            );
            continue;
        }

        float4 oj4 = sorted_pos_q[bj];
        float4 h1j4 = sorted_pos_q[bj + 1u];
        float4 h2j4 = sorted_pos_q[bj + 2u];
        float3 oj = make_float3(oj4.x, oj4.y, oj4.z);
        float3 h1j = make_float3(h1j4.x, h1j4.y, h1j4.z);
        float3 h2j = make_float3(h2j4.x, h2j4.y, h2j4.z);

        if (!CALC_E && SITES == 3u) {
            {
                float3 ois = add3(oi, shift);
                float3 d0 = sub3(ois, oj);
                float3 d1 = sub3(ois, h1j);
                float3 d2 = sub3(ois, h2j);
                float r2_0 = dot3(d0, d0);
                float r2_1 = dot3(d1, d1);
                float r2_2 = dot3(d2, d2);
                float y0, y1, y2;
                ewald_fcorr_r2_x3(r2_0, r2_1, r2_2, alpha2_div16, y0, y1, y2);
                float ir0 = rsqrtf(fmaxf(r2_0, 1.0e-12f));
                float ir1 = rsqrtf(fmaxf(r2_1, 1.0e-12f));
                float ir2 = rsqrtf(fmaxf(r2_2, 1.0e-12f));
                float ir2_0 = ir0 * ir0;
                float ir6_0 = ir2_0 * ir2_0 * ir2_0;
                float fs0 = (r2_0 < rc2)
                    ? (qq_oo * fmaf(-alpha3, y0, ir0 * ir2_0) + ir6_0 * fmaf(c12, ir6_0, -c6) * ir2_0)
                    : 0.0f;
                float fs1 = (r2_1 < rc2) ? (qq_oh * fmaf(-alpha3, y1, ir1 * ir1 * ir1)) : 0.0f;
                float fs2 = (r2_2 < rc2) ? (qq_oh * fmaf(-alpha3, y2, ir2 * ir2 * ir2)) : 0.0f;
                fo.x = fmaf(d0.x, fs0, fmaf(d1.x, fs1, fmaf(d2.x, fs2, fo.x)));
                fo.y = fmaf(d0.y, fs0, fmaf(d1.y, fs1, fmaf(d2.y, fs2, fo.y)));
                fo.z = fmaf(d0.z, fs0, fmaf(d1.z, fs1, fmaf(d2.z, fs2, fo.z)));
            }
            eval_coul_row3(add3(h1i, shift), oj, h1j, h2j, qq_oh, qq_hh, qq_hh, rc2, alpha2_div16, alpha3, fh1);
            eval_coul_row3(add3(h2i, shift), oj, h1j, h2j, qq_oh, qq_hh, qq_hh, rc2, alpha2_div16, alpha3, fh2);
            continue;
        }

        // Hoist periodic shift once to molecule i's 3 sites (saves 18 FP32 adds per pair).
        float3 ois = add3(oi, shift);
        float3 h1is = add3(h1i, shift);
        float3 h2is = add3(h2i, shift);

        float3 droo = sub3(ois, oj);
        float r2_oo = dot3(droo, droo);
        if (r2_oo < rc2) {
            float inv_r = rsqrtf(r2_oo);
            float inv_r2 = inv_r * inv_r;
            float qq = (SITES == 4u) ? 0.0f : qq_oo;
            float fcorr = (SITES == 4u) ? 0.0f : (CALC_E ? ewald_fcorr(r2_oo * alpha2_div16) : ewald_fcorr_r2(r2_oo, alpha2_div16));
            float fs_c = (SITES == 4u) ? 0.0f : qq * fmaf(-alpha3, fcorr, inv_r * inv_r2);
            float inv_r6 = inv_r2 * inv_r2 * inv_r2;
            float w_lj = inv_r6 * fmaf(c12, inv_r6, -c6);
            float fs = fs_c + w_lj * inv_r2;
            fo.x = fmaf(droo.x, fs, fo.x);
            fo.y = fmaf(droo.y, fs, fo.y);
            fo.z = fmaf(droo.z, fs, fo.z);
            if (CALC_E) {
                if (SITES != 4u) pe += qq * fmaf(-alpha, ewald_ecorr(r2_oo * alpha2_div16), inv_r);
                pe += fmaf(inv_r6, fmaf(e12, inv_r6, -e6), -vshift);
                vir += fs_c * r2_oo + w_lj;
            }
        }
        if (SITES == 4u) {
            float3 mis = add3(mi, shift);
            float3 mj_pos = mix3(oj, make_float3(cj4.x, cj4.y, cj4.z), M_ON_LINE);
            eval_coul_checked<CALC_E>(sub3(mis, mj_pos), qq_oo, rc2, alpha, alpha2_div16, alpha3, fm, pe, vir);
            eval_coul_checked<CALC_E>(sub3(mis, h1j), qq_oh, rc2, alpha, alpha2_div16, alpha3, fm, pe, vir);
            eval_coul_checked<CALC_E>(sub3(mis, h2j), qq_oh, rc2, alpha, alpha2_div16, alpha3, fm, pe, vir);
            eval_coul_checked<CALC_E>(sub3(h1is, mj_pos), qq_oh, rc2, alpha, alpha2_div16, alpha3, fh1, pe, vir);
            eval_coul_checked<CALC_E>(sub3(h1is, h1j), qq_hh, rc2, alpha, alpha2_div16, alpha3, fh1, pe, vir);
            eval_coul_checked<CALC_E>(sub3(h1is, h2j), qq_hh, rc2, alpha, alpha2_div16, alpha3, fh1, pe, vir);
            eval_coul_checked<CALC_E>(sub3(h2is, mj_pos), qq_oh, rc2, alpha, alpha2_div16, alpha3, fh2, pe, vir);
            eval_coul_checked<CALC_E>(sub3(h2is, h1j), qq_hh, rc2, alpha, alpha2_div16, alpha3, fh2, pe, vir);
            eval_coul_checked<CALC_E>(sub3(h2is, h2j), qq_hh, rc2, alpha, alpha2_div16, alpha3, fh2, pe, vir);
        } else {
            eval_coul_checked<CALC_E>(sub3(ois, h1j), qq_oh, rc2, alpha, alpha2_div16, alpha3, fo, pe, vir);
            eval_coul_checked<CALC_E>(sub3(ois, h2j), qq_oh, rc2, alpha, alpha2_div16, alpha3, fo, pe, vir);
            eval_coul_checked<CALC_E>(sub3(h1is, oj), qq_oh, rc2, alpha, alpha2_div16, alpha3, fh1, pe, vir);
            eval_coul_checked<CALC_E>(sub3(h1is, h1j), qq_hh, rc2, alpha, alpha2_div16, alpha3, fh1, pe, vir);
            eval_coul_checked<CALC_E>(sub3(h1is, h2j), qq_hh, rc2, alpha, alpha2_div16, alpha3, fh1, pe, vir);
            eval_coul_checked<CALC_E>(sub3(h2is, oj), qq_oh, rc2, alpha, alpha2_div16, alpha3, fh2, pe, vir);
            eval_coul_checked<CALC_E>(sub3(h2is, h1j), qq_hh, rc2, alpha, alpha2_div16, alpha3, fh2, pe, vir);
            eval_coul_checked<CALC_E>(sub3(h2is, h2j), qq_hh, rc2, alpha, alpha2_div16, alpha3, fh2, pe, vir);
        }
    }

    // `fm` is the force on the site with the negative charge. For an ion and for water with 3 sites, this site is the first atom.
    if (ion_i || SITES == 3u) {
        fo = add3(fo, fm);
    } else if (SITES == 4u) {
        fo = add3(fo, mul3(fm, 1.0f - 2.0f * VSITE_A));
        fh1 = add3(fh1, mul3(fm, VSITE_A));
        fh2 = add3(fh2, mul3(fm, VSITE_A));
    }

    // Intra-warp sub-group reduction across `ly = 0..lanes-1` (zero shared memory, zero barriers!).
    #pragma unroll
    for (unsigned int off = lanes >> 1u; off > 0u; off >>= 1u) {
        fo.x  += __shfl_down_sync(sub_mask, fo.x, (int)off);
        fo.y  += __shfl_down_sync(sub_mask, fo.y, (int)off);
        fo.z  += __shfl_down_sync(sub_mask, fo.z, (int)off);
        fh1.x += __shfl_down_sync(sub_mask, fh1.x, (int)off);
        fh1.y += __shfl_down_sync(sub_mask, fh1.y, (int)off);
        fh1.z += __shfl_down_sync(sub_mask, fh1.z, (int)off);
        fh2.x += __shfl_down_sync(sub_mask, fh2.x, (int)off);
        fh2.y += __shfl_down_sync(sub_mask, fh2.y, (int)off);
        fh2.z += __shfl_down_sync(sub_mask, fh2.z, (int)off);
        if (CALC_E) {
            pe  += __shfl_down_sync(sub_mask, pe, (int)off);
            vir += __shfl_down_sync(sub_mask, vir, (int)off);
        }
    }

    if (ly == 0u) {
        unsigned int orig_m = sorted_meta[s].x;
        unsigned int io = first_atom(orig_m);
        bool ion = is_ion(orig_m);
        force_pe[io] = make_float4(fo.x, fo.y, fo.z, CALC_E ? 0.5f * pe : 0.0f);
        if (!ion) {
            force_pe[io + 1u] = make_float4(fh1.x, fh1.y, fh1.z, 0.0f);
            force_pe[io + 2u] = make_float4(fh2.x, fh2.y, fh2.z, 0.0f);
            if (SITES == 4u) force_pe[io + 3u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (CALC_E) {
            if (add_vir) {
                old_pos_vir[io].w += 0.5f * vir;
            } else {
                old_pos_vir[io].w = 0.5f * vir;
                if (!ion) {
                    old_pos_vir[io + 1u].w = 0.0f;
                    old_pos_vir[io + 2u].w = 0.0f;
                }
            }
        }
    }
}

#if SITES == 3u && N_IONS == 0u
extern "C" __global__ void __launch_bounds__(128, 8) water_nb_no_e(
#else
extern "C" __global__ void water_nb_no_e(
#endif
    float4 *force_pe, float4 *old_pos_vir,
    const float4 *sorted_pos_q, const uint4 *sorted_meta,
    const unsigned int *nlist_count, const nlist_t *nlist_idx, const float4 *lj_table,
    unsigned int n_items, unsigned int max_nbr, unsigned int flags,
    float rc2, float r2_center_max,
    float c6, float c12, float e6, float e12, float vshift,
    float qq_oo, float qq_oh, float qq_hh, float alpha, float alpha2_div16, float alpha3,
    unsigned int lanes_log2, float coul_ke
) {
    water_nb_impl<false>(
        force_pe, old_pos_vir, sorted_pos_q, sorted_meta,
        nlist_count, nlist_idx, lj_table, n_items, max_nbr, flags,
        rc2, r2_center_max, c6, c12, e6, e12, vshift,
        qq_oo, qq_oh, qq_hh, alpha, alpha2_div16, alpha3, lanes_log2, coul_ke
    );
}

extern "C" __global__ void water_nb_e(
    float4 *force_pe, float4 *old_pos_vir,
    const float4 *sorted_pos_q, const uint4 *sorted_meta,
    const unsigned int *nlist_count, const nlist_t *nlist_idx, const float4 *lj_table,
    unsigned int n_items, unsigned int max_nbr, unsigned int flags,
    float rc2, float r2_center_max,
    float c6, float c12, float e6, float e12, float vshift,
    float qq_oo, float qq_oh, float qq_hh, float alpha, float alpha2_div16, float alpha3,
    unsigned int lanes_log2, float coul_ke
) {
    water_nb_impl<true>(
        force_pe, old_pos_vir, sorted_pos_q, sorted_meta,
        nlist_count, nlist_idx, lj_table, n_items, max_nbr, flags,
        rc2, r2_center_max, c6, c12, e6, e12, vshift,
        qq_oo, qq_oh, qq_hh, alpha, alpha2_div16, alpha3, lanes_log2, coul_ke
    );
}

// =========================================================================
// Bonded forces and intramolecular PME exclusions
// =========================================================================

extern "C" __global__ void bonded_excl(
    const float4 * __restrict__ pos_q,
    float4 * __restrict__ force_pe,
    float4 * __restrict__ old_pos_vir,
    unsigned int n_mol,
    unsigned int flags,
    float r0, float kb, float theta0, float sin0, float cos0, float ktheta,
    float coul_ke, float alpha, float alpha2_div16, float alpha3
) {
    unsigned int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n_mol) return;

    unsigned int io = SITES * m;
    unsigned int i1 = io + 1u;
    unsigned int i2 = io + 2u;

    float4 po = pos_q[io];
    float4 p1 = pos_q[i1];
    float4 p2 = pos_q[i2];

    float3 d1 = min_image3(make_float3(p1.x - po.x, p1.y - po.y, p1.z - po.z));
    float3 d2 = min_image3(make_float3(p2.x - po.x, p2.y - po.y, p2.z - po.z));
    float3 d12 = min_image3(make_float3(p1.x - p2.x, p1.y - p2.y, p1.z - p2.z));

    float3 fo = make_float3(0.0f, 0.0f, 0.0f);
    float3 f1 = make_float3(0.0f, 0.0f, 0.0f);
    float3 f2 = make_float3(0.0f, 0.0f, 0.0f);
    float pe = 0.0f;
    float vir = 0.0f;

    bool has_coul = (flags & 1u) != 0u;
    bool is_flex = (flags & 2u) != 0u;
    bool calc_e = (flags & 4u) != 0u;

    if (is_flex) {
        float r1 = sqrtf(dot3(d1, d1));
        float dr1 = r1 - r0;
        float fb1 = -kb * dr1 / fmaxf(r1, 1.0e-12f);
        f1 = add3(f1, mul3(d1, fb1));
        fo = sub3(fo, mul3(d1, fb1));
        if (calc_e) { pe += 0.5f * kb * dr1 * dr1; vir += fb1 * r1 * r1; }

        float r2 = sqrtf(dot3(d2, d2));
        float dr2 = r2 - r0;
        float fb2 = -kb * dr2 / fmaxf(r2, 1.0e-12f);
        f2 = add3(f2, mul3(d2, fb2));
        fo = sub3(fo, mul3(d2, fb2));
        if (calc_e) { pe += 0.5f * kb * dr2 * dr2; vir += fb2 * r2 * r2; }

        float inv_r1 = 1.0f / fmaxf(r1, 1.0e-12f);
        float inv_r2 = 1.0f / fmaxf(r2, 1.0e-12f);
        float3 u = mul3(d1, inv_r1);
        float3 v = mul3(d2, inv_r2);
        float cth = fminf(fmaxf(dot3(u, v), -0.9999999f), 0.9999999f);
        float3 cr = cross3(u, v);
        float sth = fmaxf(sqrtf(dot3(cr, cr)), 1.0e-12f);
        float x = sth * cos0 - cth * sin0;
        float x2 = x * x;
        float dth = x + x * x2 * fmaf(fmaf(fmaf(fmaf(0.022372159f, x2, 0.030381944f), x2, 0.044642857f), x2, 0.075f), x2, 0.16666667f);
        if (cth * cos0 + sth * sin0 < 0.9f) dth = acosf(cth) - theta0;
        float c = (ktheta * dth) / sth;
        float3 fa1 = mul3(sub3(v, mul3(u, cth)), c * inv_r1);
        float3 fa2 = mul3(sub3(u, mul3(v, cth)), c * inv_r2);
        f1 = add3(f1, fa1);
        f2 = add3(f2, fa2);
        fo = sub3(fo, add3(fa1, fa2));
        if (calc_e) pe += 0.5f * ktheta * dth * dth;
    }

    if (has_coul) {
        float3 dn = make_float3(0.0f, 0.0f, 0.0f);
        float qn = po.w;
        if (SITES == 4u) {
            dn = mul3(add3(d1, d2), VSITE_A);
            qn = pos_q[io + 3u].w;
        }
        float3 fn = make_float3(0.0f, 0.0f, 0.0f);
        {
            float3 dr = sub3(d1, dn);
            float r2 = dot3(dr, dr);
            float v = fminf(r2 * alpha2_div16, 1.0f);
            float qq = coul_ke * qn * p1.w;
            float fs = -qq * alpha3 * ewald_fcorr_pade(v);
            f1 = add3(f1, mul3(dr, fs));
            fn = sub3(fn, mul3(dr, fs));
            if (calc_e) { pe -= qq * alpha * ewald_ecorr(v); vir += fs * r2; }
        }
        {
            float3 dr = sub3(d2, dn);
            float r2 = dot3(dr, dr);
            float v = fminf(r2 * alpha2_div16, 1.0f);
            float qq = coul_ke * qn * p2.w;
            float fs = -qq * alpha3 * ewald_fcorr_pade(v);
            f2 = add3(f2, mul3(dr, fs));
            fn = sub3(fn, mul3(dr, fs));
            if (calc_e) { pe -= qq * alpha * ewald_ecorr(v); vir += fs * r2; }
        }
        if (SITES == 4u) {
            fo = add3(fo, mul3(fn, 1.0f - 2.0f * VSITE_A));
            f1 = add3(f1, mul3(fn, VSITE_A));
            f2 = add3(f2, mul3(fn, VSITE_A));
        } else {
            fo = add3(fo, fn);
        }
        {
            float r2 = dot3(d12, d12);
            float v = fminf(r2 * alpha2_div16, 1.0f);
            float qq = coul_ke * p1.w * p2.w;
            float fs = -qq * alpha3 * ewald_fcorr_pade(v);
            f1 = add3(f1, mul3(d12, fs));
            f2 = sub3(f2, mul3(d12, fs));
            if (calc_e) { pe -= qq * alpha * ewald_ecorr(v); vir += fs * r2; }
        }
    }

    float4 cur0 = force_pe[io];
    force_pe[io] = make_float4(cur0.x + fo.x, cur0.y + fo.y, cur0.z + fo.z, cur0.w + pe);
    float4 cur1 = force_pe[i1];
    force_pe[i1] = make_float4(cur1.x + f1.x, cur1.y + f1.y, cur1.z + f1.z, cur1.w);
    float4 cur2 = force_pe[i2];
    force_pe[i2] = make_float4(cur2.x + f2.x, cur2.y + f2.y, cur2.z + f2.z, cur2.w);
    if (calc_e) old_pos_vir[io].w += vir;
}

// =========================================================================
// Smooth PME B-spline spread and gather
// =========================================================================

__device__ __forceinline__ void bspline4_wd(float f, float w[4], float dw[4]) {
    float om = 1.0f - f;
    float f2 = f * f;
    float om2 = om * om;
    const float inv6 = 1.0f / 6.0f;
    w[0] = inv6 * om2 * om;
    w[1] = inv6 * (3.0f * f2 * f - 6.0f * f2 + 4.0f);
    w[2] = inv6 * (-3.0f * f2 * f + 3.0f * f2 + 3.0f * f + 1.0f);
    w[3] = inv6 * f2 * f;
    dw[0] = -0.5f * om2;
    dw[1] = 1.5f * f2 - 2.0f * f;
    dw[2] = -1.5f * f2 + f + 0.5f;
    dw[3] = 0.5f * f2;
}

__device__ __forceinline__ void bspline4_w(float f, float w[4]) {
    float om = 1.0f - f;
    float f2 = f * f;
    float om2 = om * om;
    const float inv6 = 1.0f / 6.0f;
    w[0] = inv6 * om2 * om;
    w[1] = inv6 * (3.0f * f2 * f - 6.0f * f2 + 4.0f);
    w[2] = inv6 * (-3.0f * f2 * f + 3.0f * f2 + 3.0f * f + 1.0f);
    w[3] = inv6 * f2 * f;
}

extern "C" __global__ void pme_spread(
    const float4 * __restrict__ pos_q,
    int * __restrict__ pme_q_i32,
    unsigned int n_atoms,
    float q_fixed_scale
) {
    unsigned int lane = threadIdx.x & 15u;
    unsigned int b = lane >> 2u;
    unsigned int c = lane & 3u;
    unsigned int stride = gridDim.x * 8u;
    for (unsigned int atom = blockIdx.x * 8u + (threadIdx.x >> 4u); atom < n_atoms; atom += stride) {
        float4 pq = pos_q[atom];
        float q = pq.w;
        if (q == 0.0f) continue;

        float sx = pq.x * INV_X, sy = pq.y * INV_Y, sz = pq.z * INV_Z;
        float ux = (sx - floorf(sx)) * (float)KX;
        float uy = (sy - floorf(sy)) * (float)KY;
        float uz = (sz - floorf(sz)) * (float)KZ;
        float ix0f = fminf(floorf(ux), (float)(KX - 1u));
        float iy0f = fminf(floorf(uy), (float)(KY - 1u));
        float iz0f = fminf(floorf(uz), (float)(KZ - 1u));

        unsigned int ix0 = (unsigned int)ix0f;
        unsigned int iy0 = (unsigned int)iy0f;
        unsigned int iz0 = (unsigned int)iz0f;

        float wx[4], wy[4], wz[4];
        bspline4_w(ux - ix0f, wx);
        bspline4_w(uy - iy0f, wy);
        bspline4_w(uz - iz0f, wz);

        unsigned int iy = iy0 + b;
        if (iy >= KY) iy -= KY;
        unsigned int iz = iz0 + c;
        if (iz >= KZ) iz -= KZ;

        float qbc = q * q_fixed_scale * wy[b] * wz[c];
        unsigned int rot = atom & 3u;
        #pragma unroll
        for (unsigned int aa = 0u; aa < 4u; aa++) {
            unsigned int a = (aa + rot) & 3u;
            unsigned int ix = ix0 + a;
            if (ix >= KX) ix -= KX;
            int val = __float2int_rn(qbc * wx[a]);
            if (val != 0) atomicAdd(&pme_q_i32[(ix * KY + iy) * KZ + iz], val);
        }
    }
}

__device__ __forceinline__ float3 pme_force_eval(float4 pq, const float * __restrict__ pme_phi) {
    float q = pq.w;
    if (q == 0.0f) return make_float3(0.0f, 0.0f, 0.0f);
    float sx = pq.x * INV_X, sy = pq.y * INV_Y, sz = pq.z * INV_Z;
    float ux = (sx - floorf(sx)) * (float)KX;
    float uy = (sy - floorf(sy)) * (float)KY;
    float uz = (sz - floorf(sz)) * (float)KZ;
    float ix0f = fminf(floorf(ux), (float)(KX - 1u));
    float iy0f = fminf(floorf(uy), (float)(KY - 1u));
    float iz0f = fminf(floorf(uz), (float)(KZ - 1u));

    unsigned int ix0 = (unsigned int)ix0f;
    unsigned int iy0 = (unsigned int)iy0f;
    unsigned int iz0 = (unsigned int)iz0f;

    float wx[4], wy[4], wz[4], dwx[4], dwy[4], dwz[4];
    bspline4_wd(ux - ix0f, wx, dwx);
    bspline4_wd(uy - iy0f, wy, dwy);
    bspline4_wd(uz - iz0f, wz, dwz);

    unsigned int iz_idx[4];
    #pragma unroll
    for (unsigned int c = 0u; c < 4u; c++) {
        unsigned int iz = iz0 + c;
        iz_idx[c] = (iz < KZ) ? iz : (iz - KZ);
    }

    float4 fxv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 fyv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 fzv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (unsigned int a = 0u; a < 4u; a++) {
        unsigned int ix = ix0 + a;
        if (ix >= KX) ix -= KX;
        unsigned int ox = ix * KY;
        float4 s_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 d_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (unsigned int b = 0u; b < 4u; b++) {
            unsigned int iy = iy0 + b;
            if (iy >= KY) iy -= KY;
            unsigned int oxy = (ox + iy) * KZ;
            float p0 = pme_phi[oxy + iz_idx[0]];
            float p1 = pme_phi[oxy + iz_idx[1]];
            float p2 = pme_phi[oxy + iz_idx[2]];
            float p3 = pme_phi[oxy + iz_idx[3]];
            s_a.x = fmaf(wy[b], p0, s_a.x); s_a.y = fmaf(wy[b], p1, s_a.y);
            s_a.z = fmaf(wy[b], p2, s_a.z); s_a.w = fmaf(wy[b], p3, s_a.w);
            d_a.x = fmaf(dwy[b], p0, d_a.x); d_a.y = fmaf(dwy[b], p1, d_a.y);
            d_a.z = fmaf(dwy[b], p2, d_a.z); d_a.w = fmaf(dwy[b], p3, d_a.w);
        }
        fxv.x = fmaf(dwx[a], s_a.x, fxv.x); fxv.y = fmaf(dwx[a], s_a.y, fxv.y);
        fxv.z = fmaf(dwx[a], s_a.z, fxv.z); fxv.w = fmaf(dwx[a], s_a.w, fxv.w);
        fyv.x = fmaf(wx[a], d_a.x, fyv.x); fyv.y = fmaf(wx[a], d_a.y, fyv.y);
        fyv.z = fmaf(wx[a], d_a.z, fyv.z); fyv.w = fmaf(wx[a], d_a.w, fyv.w);
        fzv.x = fmaf(wx[a], s_a.x, fzv.x); fzv.y = fmaf(wx[a], s_a.y, fzv.y);
        fzv.z = fmaf(wx[a], s_a.z, fzv.z); fzv.w = fmaf(wx[a], s_a.w, fzv.w);
    }

    float dx = fmaf(fxv.x, wz[0], fmaf(fxv.y, wz[1], fmaf(fxv.z, wz[2], fxv.w * wz[3])));
    float dy = fmaf(fyv.x, wz[0], fmaf(fyv.y, wz[1], fmaf(fyv.z, wz[2], fyv.w * wz[3])));
    float dz = fmaf(fzv.x, dwz[0], fmaf(fzv.y, dwz[1], fmaf(fzv.z, dwz[2], fzv.w * dwz[3])));
    return make_float3(-q * (float)KX * INV_X * dx, -q * (float)KY * INV_Y * dy, -q * (float)KZ * INV_Z * dz);
}

extern "C" __global__ void pme_gather(
    const float4 * __restrict__ pos_q,
    float4 * __restrict__ force_pe,
    const float * __restrict__ pme_phi,
    unsigned int n_atoms,
    float scale
) {
    // 4 threads for each atom (32 atoms in each 128-thread block) read 4 adjacent `iz` floats together.
    unsigned int c = threadIdx.x & 3u;
    unsigned int i = blockIdx.x * 32u + (threadIdx.x >> 2u);
    float4 pq = (i < n_atoms) ? pos_q[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float q = pq.w;

    float fx_c = 0.0f, fy_c = 0.0f, fz_c = 0.0f;
    if (q != 0.0f) {
        float sx = pq.x * INV_X, sy = pq.y * INV_Y, sz = pq.z * INV_Z;
        float ux = (sx - floorf(sx)) * (float)KX;
        float uy = (sy - floorf(sy)) * (float)KY;
        float uz = (sz - floorf(sz)) * (float)KZ;
        float ix0f = fminf(floorf(ux), (float)(KX - 1u));
        float iy0f = fminf(floorf(uy), (float)(KY - 1u));
        float iz0f = fminf(floorf(uz), (float)(KZ - 1u));

        unsigned int ix0 = (unsigned int)ix0f;
        unsigned int iy0 = (unsigned int)iy0f;
        unsigned int iz0 = (unsigned int)iz0f;

        float wx[4], wy[4], wz[4], dwx[4], dwy[4], dwz[4];
        bspline4_wd(ux - ix0f, wx, dwx);
        bspline4_wd(uy - iy0f, wy, dwy);
        bspline4_wd(uz - iz0f, wz, dwz);

        unsigned int iz = iz0 + c;
        if (iz >= KZ) iz -= KZ;

        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
        #pragma unroll
        for (unsigned int a = 0u; a < 4u; a++) {
            unsigned int ix = ix0 + a;
            if (ix >= KX) ix -= KX;
            unsigned int ox = ix * KY;
            float s_a = 0.0f, d_a = 0.0f;
            #pragma unroll
            for (unsigned int b = 0u; b < 4u; b++) {
                unsigned int iy = iy0 + b;
                if (iy >= KY) iy -= KY;
                float p = pme_phi[(ox + iy) * KZ + iz];
                s_a = fmaf(wy[b], p, s_a);
                d_a = fmaf(dwy[b], p, d_a);
            }
            fx = fmaf(dwx[a], s_a, fx);
            fy = fmaf(wx[a], d_a, fy);
            fz = fmaf(wx[a], s_a, fz);
        }
        fx_c = fx * wz[c];
        fy_c = fy * wz[c];
        fz_c = fz * dwz[c];
    }

    fx_c += __shfl_xor_sync(0xffffffffu, fx_c, 2);
    fy_c += __shfl_xor_sync(0xffffffffu, fy_c, 2);
    fz_c += __shfl_xor_sync(0xffffffffu, fz_c, 2);
    fx_c += __shfl_xor_sync(0xffffffffu, fx_c, 1);
    fy_c += __shfl_xor_sync(0xffffffffu, fy_c, 1);
    fz_c += __shfl_xor_sync(0xffffffffu, fz_c, 1);

    if (c == 0u && q != 0.0f) {
        float sc = -q * scale;
        float4 cur = force_pe[i];
        force_pe[i] = make_float4(
            fmaf(sc * (float)KX * INV_X, fx_c, cur.x),
            fmaf(sc * (float)KY * INV_Y, fy_c, cur.y),
            fmaf(sc * (float)KZ * INV_Z, fz_c, cur.z),
            cur.w
        );
    }
}

// =========================================================================
// 3D Stockham PME FFT (pencil modes 0..4 and fused dynamic-shared plane mode)
// =========================================================================

#define TWO_PI 6.28318530717958647692f

__device__ __forceinline__ float2 cmul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ float2 cadd(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float2 csub(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }

__device__ __forceinline__ void fft8(float2 a[8], float dir) {
    float2 b0 = cadd(a[0], a[4]), b1 = csub(a[0], a[4]), b2 = cadd(a[2], a[6]), b3 = csub(a[2], a[6]);
    float2 c0 = cadd(a[1], a[5]), c1 = csub(a[1], a[5]), c2 = cadd(a[3], a[7]), c3 = csub(a[3], a[7]);
    b3 = make_float2(-dir * b3.y, dir * b3.x);
    c3 = make_float2(-dir * c3.y, dir * c3.x);
    float2 e0 = cadd(b0, b2), e1 = cadd(b1, b3), e2 = csub(b0, b2), e3 = csub(b1, b3);
    float2 o0 = cadd(c0, c2), o1 = cadd(c1, c3), o2 = csub(c0, c2), o3 = csub(c1, c3);
    const float h = 0.7071067811865476f;
    o1 = make_float2(h * (o1.x - dir * o1.y), h * (o1.y + dir * o1.x));
    o2 = make_float2(-dir * o2.y, dir * o2.x);
    o3 = make_float2(h * (-o3.x - dir * o3.y), h * (dir * o3.x - o3.y));
    a[0] = cadd(e0, o0); a[1] = cadd(e1, o1); a[2] = cadd(e2, o2); a[3] = cadd(e3, o3);
    a[4] = csub(e0, o0); a[5] = csub(e1, o1); a[6] = csub(e2, o2); a[7] = csub(e3, o3);
}

__device__ __forceinline__ unsigned int get_factor_val(unsigned int f0, unsigned int f1, unsigned int s) {
    return (s < 4u) ? ((f0 >> (s * 8u)) & 0xFFu) : ((f1 >> ((s - 4u) * 8u)) & 0xFFu);
}

template <unsigned int N_STAGES, unsigned int F0, unsigned int F1>
__device__ unsigned int run_stockham_tile(
    float2 *s_tile, unsigned int tid, unsigned int K, unsigned int nb_tile, float dir, unsigned int src_idx
) {
    #define T(buf, pencil, i) s_tile[((buf) * 8u + (pencil)) * FFT_TILE + (i)]
    unsigned int m = 1u;
    unsigned int cur = src_idx;
    #pragma unroll
    for (unsigned int s = 0u; s < N_STAGES; s++) {
        unsigned int r = get_factor_val(F0, F1, s);
        unsigned int nxt = 1u - cur;
        unsigned int rm = r * m;
        unsigned int qm = K / r;
        unsigned int total_bf = nb_tile * qm;

        for (unsigned int bf = tid; bf < total_bf; bf += 128u) {
            unsigned int p = bf / qm;
            unsigned int t = bf - p * qm;
            unsigned int j = t / m;
            unsigned int k = t - j * m;
            unsigned int ib = j * m + k;
            unsigned int ob = j * rm + k;
            float base_ang = dir * TWO_PI * (float)k / (float)rm;

            if (r == 8u) {
                float2 a[8];
                #pragma unroll
                for (unsigned int n = 0u; n < 8u; n++) a[n] = T(cur, p, ib + n * qm);
                if (m > 1u && k > 0u) {
                    float sn, cs; __sincosf(base_ang, &sn, &cs);
                    float2 w1 = make_float2(cs, sn), w2 = cmul(w1, w1), w4 = cmul(w2, w2);
                    a[1] = cmul(a[1], w1);
                    a[2] = cmul(a[2], w2);
                    a[3] = cmul(a[3], cmul(w2, w1));
                    a[4] = cmul(a[4], w4);
                    a[5] = cmul(a[5], cmul(w4, w1));
                    a[6] = cmul(a[6], cmul(w4, w2));
                    a[7] = cmul(a[7], cmul(cmul(w4, w2), w1));
                }
                fft8(a, dir);
                #pragma unroll
                for (unsigned int n = 0u; n < 8u; n++) T(nxt, p, ob + n * m) = a[n];
            } else if (r == 2u) {
                float2 a0 = T(cur, p, ib), a1 = T(cur, p, ib + qm);
                if (m > 1u && k > 0u) {
                    float sn, cs; __sincosf(base_ang, &sn, &cs);
                    a1 = cmul(a1, make_float2(cs, sn));
                }
                T(nxt, p, ob) = cadd(a0, a1);
                T(nxt, p, ob + m) = csub(a0, a1);
            } else if (r == 4u) {
                float2 a0 = T(cur, p, ib), a1 = T(cur, p, ib + qm);
                float2 a2 = T(cur, p, ib + 2u * qm), a3 = T(cur, p, ib + 3u * qm);
                if (m > 1u && k > 0u) {
                    float sn, cs; __sincosf(base_ang, &sn, &cs);
                    float2 w1 = make_float2(cs, sn), w2 = cmul(w1, w1), w3 = cmul(w2, w1);
                    a1 = cmul(a1, w1); a2 = cmul(a2, w2); a3 = cmul(a3, w3);
                }
                float2 t0 = cadd(a0, a2), t1 = csub(a0, a2), t2 = cadd(a1, a3), t3 = csub(a1, a3);
                float2 t3r = make_float2(-dir * t3.y, dir * t3.x);
                T(nxt, p, ob) = cadd(t0, t2);
                T(nxt, p, ob + m) = cadd(t1, t3r);
                T(nxt, p, ob + 2u * m) = csub(t0, t2);
                T(nxt, p, ob + 3u * m) = csub(t1, t3r);
            } else if (r == 3u) {
                float2 a0 = T(cur, p, ib), a1 = T(cur, p, ib + qm), a2 = T(cur, p, ib + 2u * qm);
                if (m > 1u && k > 0u) {
                    float sn, cs; __sincosf(base_ang, &sn, &cs);
                    float2 w1 = make_float2(cs, sn), w2 = cmul(w1, w1);
                    a1 = cmul(a1, w1); a2 = cmul(a2, w2);
                }
                float2 sum12 = cadd(a1, a2), dif12 = csub(a1, a2);
                float2 mid = make_float2(a0.x - 0.5f * sum12.x, a0.y - 0.5f * sum12.y);
                float s3 = dir * 0.8660254037844386f;
                float2 rot = make_float2(-s3 * dif12.y, s3 * dif12.x);
                T(nxt, p, ob) = cadd(a0, sum12);
                T(nxt, p, ob + m) = cadd(mid, rot);
                T(nxt, p, ob + 2u * m) = csub(mid, rot);
            } else {
                float2 a0 = T(cur, p, ib), a1 = T(cur, p, ib + qm), a2 = T(cur, p, ib + 2u * qm);
                float2 a3 = T(cur, p, ib + 3u * qm), a4 = T(cur, p, ib + 4u * qm);
                if (m > 1u && k > 0u) {
                    float sn, cs; __sincosf(base_ang, &sn, &cs);
                    float2 w1 = make_float2(cs, sn), w2 = cmul(w1, w1), w3 = cmul(w2, w1), w4 = cmul(w2, w2);
                    a1 = cmul(a1, w1); a2 = cmul(a2, w2); a3 = cmul(a3, w3); a4 = cmul(a4, w4);
                }
                float2 s14 = cadd(a1, a4), d14 = csub(a1, a4), s23 = cadd(a2, a3), d23 = csub(a2, a3);
                const float c51 = 0.3090169943749474f, c52 = -0.8090169943749474f;
                float s51 = dir * 0.9510565162951536f, s52 = dir * 0.5877852522924731f;
                float2 m1 = make_float2(a0.x + c51 * s14.x + c52 * s23.x, a0.y + c51 * s14.y + c52 * s23.y);
                float2 r1 = make_float2(-(s51 * d14.y + s52 * d23.y), (s51 * d14.x + s52 * d23.x));
                float2 m2 = make_float2(a0.x + c52 * s14.x + c51 * s23.x, a0.y + c52 * s14.y + c51 * s23.y);
                float2 r2 = make_float2(-(s52 * d14.y - s51 * d23.y), (s52 * d14.x - s51 * d23.x));
                T(nxt, p, ob) = cadd(a0, cadd(s14, s23));
                T(nxt, p, ob + m) = cadd(m1, r1);
                T(nxt, p, ob + 2u * m) = cadd(m2, r2);
                T(nxt, p, ob + 3u * m) = csub(m2, r2);
                T(nxt, p, ob + 4u * m) = csub(m1, r1);
            }
        }
        __syncthreads();
        cur = nxt;
        m = rm;
    }
    #undef T
    return cur;
}

extern "C" __global__ void pme_fft_0(
    int * __restrict__ pme_q_i32,
    float2 * __restrict__ pme_fft_a,
    float inv_q_fixed,
    unsigned int pairs
) {
    extern __shared__ float2 s_tile[];
    #define T(buf, pencil, i) s_tile[((buf) * 8u + (pencil)) * FFT_TILE + (i)]
    unsigned int tid = threadIdx.x;
    unsigned int a = blockIdx.x;
    unsigned int z0 = blockIdx.y * 16u;
    const unsigned int half_k = KZ >> 1u;
    const unsigned int kh = half_k + 1u;
    unsigned int lines = min(16u, KY - z0);
    unsigned int total_in = (lines >> 1u) * KZ;

    for (unsigned int idx = tid; idx < total_in; idx += 128u) {
        unsigned int p = idx / KZ;
        unsigned int iz = idx - p * KZ;
        unsigned int q_idx = (a * KY + (z0 + 2u * p)) * KZ + iz;
        int q0 = pme_q_i32[q_idx];
        int q1 = pme_q_i32[q_idx + KZ];
        if (pairs != 0u && (iz & 1u) != 0u) {
            if (pme_q_i32[q_idx - 1u] < 0) q0 += 1;
            if (pme_q_i32[q_idx + KZ - 1u] < 0) q1 += 1;
        }
        T(0, p, iz) = make_float2((float)q0 * inv_q_fixed, (float)q1 * inv_q_fixed);
    }
    __syncthreads();
    unsigned int total_q = lines * KZ;
    for (unsigned int idx = tid; idx < total_q; idx += 128u) {
        pme_q_i32[(a * KY + z0) * KZ + idx] = 0;
    }
    unsigned int cur = run_stockham_tile<FFT_STAGES_Z, FFT_F0_Z, FFT_F1_Z>(s_tile, tid, KZ, lines >> 1u, -1.0f, 0u);
    unsigned int total_out = kh * lines;
    for (unsigned int idx = tid; idx < total_out; idx += 128u) {
        unsigned int iz = idx / lines;
        unsigned int l = idx - iz * lines;
        float2 u = T(cur, l >> 1u, iz);
        float2 v = T(cur, l >> 1u, iz == 0u ? 0u : KZ - iz);
        float2 val = ((l & 1u) == 0u) ? make_float2(u.x + v.x, u.y - v.y) : make_float2(u.y + v.y, v.x - u.x);
        pme_fft_a[(iz * KX + a) * KY + (z0 + l)] = make_float2(0.5f * val.x, 0.5f * val.y);
    }
    #undef T
}

extern "C" __global__ void pme_fft_1(const float2 * __restrict__ pme_fft_a, float2 * __restrict__ pme_fft_b) {
    extern __shared__ float2 s_tile[];
    #define T(buf, pencil, i) s_tile[((buf) * 8u + (pencil)) * FFT_TILE + (i)]
    unsigned int tid = threadIdx.x;
    unsigned int a = blockIdx.x;
    unsigned int b0 = blockIdx.y * 8u;
    unsigned int nb_tile = min(8u, KX - b0);
    unsigned int total = nb_tile * KY;
    for (unsigned int idx = tid; idx < total; idx += 128u) {
        unsigned int p = idx / KY;
        unsigned int iy = idx - p * KY;
        T(0, p, iy) = pme_fft_a[(a * KX + (b0 + p)) * KY + iy];
    }
    __syncthreads();
    unsigned int cur = run_stockham_tile<FFT_STAGES_Y, FFT_F0_Y, FFT_F1_Y>(s_tile, tid, KY, nb_tile, -1.0f, 0u);
    for (unsigned int idx = tid; idx < total; idx += 128u) {
        unsigned int iy = idx / nb_tile;
        unsigned int p = idx - iy * nb_tile;
        pme_fft_b[(a * KY + iy) * KX + (b0 + p)] = T(cur, p, iy);
    }
    #undef T
}

extern "C" __global__ void pme_fft_2(
    float2 * __restrict__ pme_fft_a, float2 * __restrict__ pme_fft_b,
    const float2 * __restrict__ pme_g_table, unsigned int compute_energy, unsigned int ev_offset
) {
    extern __shared__ float2 s_tile[];
    __shared__ float2 s_ev[128];
    #define T(buf, pencil, i) s_tile[((buf) * 8u + (pencil)) * FFT_TILE + (i)]
    unsigned int tid = threadIdx.x;
    unsigned int a = blockIdx.x;
    unsigned int b0 = blockIdx.y * 8u;
    unsigned int nb_tile = min(8u, KY - b0);
    unsigned int total = nb_tile * KX;
    for (unsigned int idx = tid; idx < total; idx += 128u) {
        unsigned int p = idx / KX;
        unsigned int ix = idx - p * KX;
        T(0, p, ix) = pme_fft_b[(a * KY + (b0 + p)) * KX + ix];
    }
    __syncthreads();
    unsigned int cur = run_stockham_tile<FFT_STAGES_X, FFT_F0_X, FFT_F1_X>(s_tile, tid, KX, nb_tile, -1.0f, 0u);

    const unsigned int half_k = KZ >> 1u;
    float mult = (a == 0u || a == half_k) ? 0.5f : 1.0f;
    float2 ev_local = make_float2(0.0f, 0.0f);
    for (unsigned int idx = tid; idx < total; idx += 128u) {
        unsigned int p = idx / KX;
        unsigned int ix = idx - p * KX;
        float2 val = T(cur, p, ix);
        float2 gv = pme_g_table[(a * KY + (b0 + p)) * KX + ix];
        if (compute_energy != 0u) {
            float e = mult * gv.x * (val.x * val.x + val.y * val.y);
            ev_local.x += e;
            ev_local.y += e * gv.y;
        }
        T(cur, p, ix) = make_float2(val.x * gv.x, val.y * gv.x);
    }
    if (compute_energy != 0u) {
        s_ev[tid] = ev_local;
        __syncthreads();
        for (unsigned int s = 64u; s >= 1u; s >>= 1u) {
            if (tid < s) { s_ev[tid].x += s_ev[tid + s].x; s_ev[tid].y += s_ev[tid + s].y; }
            __syncthreads();
        }
        if (tid == 0u) pme_fft_b[ev_offset + a * gridDim.y + blockIdx.y] = s_ev[0];
    } else {
        __syncthreads();
    }

    unsigned int cur2 = run_stockham_tile<FFT_STAGES_X, FFT_F0_X, FFT_F1_X>(s_tile, tid, KX, nb_tile, 1.0f, cur);
    for (unsigned int idx = tid; idx < total; idx += 128u) {
        unsigned int ix = idx / nb_tile;
        unsigned int p = idx - ix * nb_tile;
        pme_fft_a[(a * KX + ix) * KY + (b0 + p)] = T(cur2, p, ix);
    }
    #undef T
}

extern "C" __global__ void pme_fft_3(const float2 * __restrict__ pme_fft_a, float2 * __restrict__ pme_fft_b) {
    extern __shared__ float2 s_tile[];
    #define T(buf, pencil, i) s_tile[((buf) * 8u + (pencil)) * FFT_TILE + (i)]
    unsigned int tid = threadIdx.x;
    unsigned int a = blockIdx.x;
    unsigned int b0 = blockIdx.y * 8u;
    const unsigned int kh = (KZ >> 1u) + 1u;
    unsigned int nb_tile = min(8u, KX - b0);
    unsigned int total = nb_tile * KY;
    for (unsigned int idx = tid; idx < total; idx += 128u) {
        unsigned int p = idx / KY;
        unsigned int iy = idx - p * KY;
        T(0, p, iy) = pme_fft_a[(a * KX + (b0 + p)) * KY + iy];
    }
    __syncthreads();
    unsigned int cur = run_stockham_tile<FFT_STAGES_Y, FFT_F0_Y, FFT_F1_Y>(s_tile, tid, KY, nb_tile, 1.0f, 0u);
    for (unsigned int idx = tid; idx < total; idx += 128u) {
        unsigned int iy = idx / nb_tile;
        unsigned int p = idx - iy * nb_tile;
        pme_fft_b[(iy * kh + a) * KX + (b0 + p)] = T(cur, p, iy);
    }
    #undef T
}

extern "C" __global__ void pme_fft_4(float2 * __restrict__ pme_fft_a, const float2 * __restrict__ pme_fft_b) {
    extern __shared__ float2 s_tile[];
    #define T(buf, pencil, i) s_tile[((buf) * 8u + (pencil)) * FFT_TILE + (i)]
    unsigned int tid = threadIdx.x;
    unsigned int a = blockIdx.x;
    unsigned int z0 = blockIdx.y * 16u;
    const unsigned int half_k = KZ >> 1u;
    const unsigned int kh = half_k + 1u;
    unsigned int lines = min(16u, KX - z0);
    unsigned int total_in = kh * (lines >> 1u);
    for (unsigned int idx = tid; idx < total_in; idx += 128u) {
        unsigned int iz = idx / (lines >> 1u);
        unsigned int p = idx - iz * (lines >> 1u);
        unsigned int k = (a * kh + iz) * KX + (z0 + 2u * p);
        float2 v = pme_fft_b[k];
        float2 w = pme_fft_b[k + 1u];
        if (iz > 0u && iz < half_k) {
            T(0, p, iz) = make_float2(v.x - w.y, v.y + w.x);
            T(0, p, KZ - iz) = make_float2(v.x + w.y, w.x - v.y);
        } else {
            T(0, p, iz) = make_float2(v.x, w.x);
        }
    }
    __syncthreads();
    unsigned int cur = run_stockham_tile<FFT_STAGES_Z, FFT_F0_Z, FFT_F1_Z>(s_tile, tid, KZ, lines >> 1u, 1.0f, 0u);
    unsigned int total_out = lines * half_k;
    for (unsigned int idx = tid; idx < total_out; idx += 128u) {
        unsigned int l = idx / half_k;
        unsigned int izp = idx - l * half_k;
        unsigned int iz = izp << 1u;
        float2 v0 = T(cur, l >> 1u, iz);
        float2 v1 = T(cur, l >> 1u, iz + 1u);
        pme_fft_a[((z0 + l) * KY + a) * half_k + izp] =
            ((l & 1u) == 0u) ? make_float2(v0.x, v1.x) : make_float2(v0.y, v1.y);
    }
    #undef T
}

#if USE_FFT_PLANE
__device__ __forceinline__ unsigned int plane_addr(unsigned int axis, unsigned int l, unsigned int e) {
    return (axis == 0u) ? (l * (KY + 1u) + e) : (e * (KY + 1u) + l);
}

template <unsigned int AXIS, unsigned int N_STAGES, unsigned int F0, unsigned int F1>
__device__ void plane_fft(float2 *s_plane, unsigned int tid, float dir) {
    const unsigned int NT = 512u;
    const unsigned int len = (AXIS == 0u) ? KY : KX;
    const unsigned int lines = (AXIS == 0u) ? KX : KY;
    unsigned int m = 1u;
    #pragma unroll
    for (unsigned int s = 0u; s < N_STAGES; s++) {
        unsigned int r = get_factor_val(F0, F1, s);
        unsigned int rm = r * m;
        unsigned int qm = len / r;
        unsigned int total_bf = lines * qm;
        unsigned int n_bf = (total_bf + NT - 1u) / NT;
        float2 o[PLANE_REG_SLOTS];
        #pragma unroll
        for (unsigned int j = 0u; j < PLANE_MAX_BF; j++) {
            if (j >= n_bf) break;
            unsigned int bf = tid + j * NT;
            if (bf < total_bf) {
                unsigned int l = (AXIS == 0u) ? (bf / qm) : (bf % lines);
                unsigned int t = (AXIS == 0u) ? (bf - l * qm) : (bf / lines);
                unsigned int jj = t / m;
                unsigned int k = t - jj * m;
                unsigned int ib = jj * m + k;
                float base_ang = dir * TWO_PI * (float)k / (float)rm;
                float2 a0 = s_plane[plane_addr(AXIS, l, ib)];
                float2 a1 = s_plane[plane_addr(AXIS, l, ib + qm)];
                if (r == 8u) {
                    float2 a[8];
                    a[0] = a0; a[1] = a1;
                    #pragma unroll
                    for (unsigned int n = 2u; n < 8u; n++) a[n] = s_plane[plane_addr(AXIS, l, ib + n * qm)];
                    if (m > 1u && k > 0u) {
                        float sn, cs; __sincosf(base_ang, &sn, &cs);
                        float2 w1 = make_float2(cs, sn), w2 = cmul(w1, w1), w4 = cmul(w2, w2);
                        a[1] = cmul(a[1], w1); a[2] = cmul(a[2], w2); a[3] = cmul(a[3], cmul(w2, w1));
                        a[4] = cmul(a[4], w4); a[5] = cmul(a[5], cmul(w4, w1));
                        a[6] = cmul(a[6], cmul(w4, w2)); a[7] = cmul(a[7], cmul(cmul(w4, w2), w1));
                    }
                    fft8(a, dir);
                    #pragma unroll
                    for (unsigned int n = 0u; n < 8u; n++) o[j * 8u + n] = a[n];
                } else if (r == 2u) {
                    if (m > 1u && k > 0u) { float sn, cs; __sincosf(base_ang, &sn, &cs); a1 = cmul(a1, make_float2(cs, sn)); }
                    o[j * 2u] = cadd(a0, a1); o[j * 2u + 1u] = csub(a0, a1);
                } else if (r == 4u) {
                    float2 a2 = s_plane[plane_addr(AXIS, l, ib + 2u * qm)];
                    float2 a3 = s_plane[plane_addr(AXIS, l, ib + 3u * qm)];
                    if (m > 1u && k > 0u) {
                        float sn, cs; __sincosf(base_ang, &sn, &cs);
                        float2 w1 = make_float2(cs, sn), w2 = cmul(w1, w1), w3 = cmul(w2, w1);
                        a1 = cmul(a1, w1); a2 = cmul(a2, w2); a3 = cmul(a3, w3);
                    }
                    float2 t0 = cadd(a0, a2), t1 = csub(a0, a2), t2 = cadd(a1, a3), t3 = csub(a1, a3);
                    float2 t3r = make_float2(-dir * t3.y, dir * t3.x);
                    o[j * 4u] = cadd(t0, t2); o[j * 4u + 1u] = cadd(t1, t3r);
                    o[j * 4u + 2u] = csub(t0, t2); o[j * 4u + 3u] = csub(t1, t3r);
                } else if (r == 3u) {
                    float2 a2 = s_plane[plane_addr(AXIS, l, ib + 2u * qm)];
                    if (m > 1u && k > 0u) {
                        float sn, cs; __sincosf(base_ang, &sn, &cs);
                        float2 w1 = make_float2(cs, sn), w2 = cmul(w1, w1);
                        a1 = cmul(a1, w1); a2 = cmul(a2, w2);
                    }
                    float2 sum12 = cadd(a1, a2), dif12 = csub(a1, a2);
                    float2 mid = make_float2(a0.x - 0.5f * sum12.x, a0.y - 0.5f * sum12.y);
                    float s3 = dir * 0.8660254037844386f;
                    float2 rot = make_float2(-s3 * dif12.y, s3 * dif12.x);
                    o[j * 3u] = cadd(a0, sum12); o[j * 3u + 1u] = cadd(mid, rot); o[j * 3u + 2u] = csub(mid, rot);
                } else {
                    float2 a2 = s_plane[plane_addr(AXIS, l, ib + 2u * qm)];
                    float2 a3 = s_plane[plane_addr(AXIS, l, ib + 3u * qm)];
                    float2 a4 = s_plane[plane_addr(AXIS, l, ib + 4u * qm)];
                    if (m > 1u && k > 0u) {
                        float sn, cs; __sincosf(base_ang, &sn, &cs);
                        float2 w1 = make_float2(cs, sn), w2 = cmul(w1, w1), w3 = cmul(w2, w1), w4 = cmul(w2, w2);
                        a1 = cmul(a1, w1); a2 = cmul(a2, w2); a3 = cmul(a3, w3); a4 = cmul(a4, w4);
                    }
                    float2 s14 = cadd(a1, a4), d14 = csub(a1, a4), s23 = cadd(a2, a3), d23 = csub(a2, a3);
                    const float c51 = 0.3090169943749474f, c52 = -0.8090169943749474f;
                    float s51 = dir * 0.9510565162951536f, s52 = dir * 0.5877852522924731f;
                    float2 m1 = make_float2(a0.x + c51 * s14.x + c52 * s23.x, a0.y + c51 * s14.y + c52 * s23.y);
                    float2 r1 = make_float2(-(s51 * d14.y + s52 * d23.y), (s51 * d14.x + s52 * d23.x));
                    float2 m2 = make_float2(a0.x + c52 * s14.x + c51 * s23.x, a0.y + c52 * s14.y + c51 * s23.y);
                    float2 r2 = make_float2(-(s52 * d14.y - s51 * d23.y), (s52 * d14.x - s51 * d23.x));
                    o[j * 5u] = cadd(a0, cadd(s14, s23));
                    o[j * 5u + 1u] = cadd(m1, r1); o[j * 5u + 2u] = cadd(m2, r2);
                    o[j * 5u + 3u] = csub(m2, r2); o[j * 5u + 4u] = csub(m1, r1);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (unsigned int j = 0u; j < PLANE_MAX_BF; j++) {
            if (j >= n_bf) break;
            unsigned int bf = tid + j * NT;
            if (bf < total_bf) {
                unsigned int l = (AXIS == 0u) ? (bf / qm) : (bf % lines);
                unsigned int t = (AXIS == 0u) ? (bf - l * qm) : (bf / lines);
                unsigned int jj = t / m;
                unsigned int k = t - jj * m;
                unsigned int ob = jj * rm + k;
                #pragma unroll
                for (unsigned int n = 0u; n < 8u; n++) {
                    if (n < r) s_plane[plane_addr(AXIS, l, ob + n * m)] = o[j * r + n];
                }
            }
        }
        __syncthreads();
        m = rm;
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void pme_fft_plane(
    const float2 * __restrict__ pme_fft_a, float2 * __restrict__ pme_fft_b,
    const float2 * __restrict__ pme_g_table, unsigned int n_ev, unsigned int compute_energy, unsigned int ev_offset
) {
    extern __shared__ float2 s_plane[];
    __shared__ float2 s_ev[512];
    const unsigned int NT = 512u;
    unsigned int tid = threadIdx.x;
    unsigned int iz = blockIdx.x;
    const unsigned int kp = KY + 1u;
    const unsigned int half_k = KZ >> 1u;
    const unsigned int kh = half_k + 1u;
    const unsigned int kk = KX * KY;

    for (unsigned int idx = tid; idx < kk; idx += NT) {
        unsigned int ix = idx / KY;
        unsigned int iy = idx - ix * KY;
        s_plane[ix * kp + iy] = pme_fft_a[iz * kk + idx];
    }
    __syncthreads();

    plane_fft<0u, FFT_STAGES_Y, FFT_F0_Y, FFT_F1_Y>(s_plane, tid, -1.0f);
    plane_fft<1u, FFT_STAGES_X, FFT_F0_X, FFT_F1_X>(s_plane, tid, -1.0f);

    float mult = (iz == 0u || iz == half_k) ? 0.5f : 1.0f;
    float2 ev_local = make_float2(0.0f, 0.0f);
    for (unsigned int idx = tid; idx < kk; idx += NT) {
        unsigned int iy = idx / KX;
        unsigned int ix = idx - iy * KX;
        unsigned int sa = ix * kp + iy;
        float2 val = s_plane[sa];
        float2 gv = pme_g_table[iz * kk + idx];
        if (compute_energy != 0u) {
            float e = mult * gv.x * (val.x * val.x + val.y * val.y);
            ev_local.x += e;
            ev_local.y += e * gv.y;
        }
        s_plane[sa] = make_float2(val.x * gv.x, val.y * gv.x);
    }
    if (compute_energy != 0u) {
        s_ev[tid] = ev_local;
        __syncthreads();
        for (unsigned int s = NT / 2u; s >= 1u; s >>= 1u) {
            if (tid < s) { s_ev[tid].x += s_ev[tid + s].x; s_ev[tid].y += s_ev[tid + s].y; }
            __syncthreads();
        }
        if (tid < n_ev) pme_fft_b[ev_offset + iz * n_ev + tid] = (tid == 0u) ? s_ev[0] : make_float2(0.0f, 0.0f);
    } else {
        __syncthreads();
    }

    plane_fft<1u, FFT_STAGES_X, FFT_F0_X, FFT_F1_X>(s_plane, tid, 1.0f);
    plane_fft<0u, FFT_STAGES_Y, FFT_F0_Y, FFT_F1_Y>(s_plane, tid, 1.0f);

    for (unsigned int idx = tid; idx < kk; idx += NT) {
        unsigned int iy = idx / KX;
        unsigned int ix = idx - iy * KX;
        pme_fft_b[(iy * kh + iz) * KX + ix] = s_plane[ix * kp + iy];
    }
}
#endif

// =========================================================================
// Velocity-Verlet, SETTLE, and fused `water_step` (zeroing `force_pe` for Newton!)
// =========================================================================

extern "C" __global__ void vv_step(
    float4 * __restrict__ pos_q,
    float4 * __restrict__ vel_im,
    float4 * __restrict__ force_pe,
    float4 * __restrict__ old_pos_vir,
    unsigned int n_atoms,
    unsigned int mode,
    unsigned int zero_vir,
    float kick_dt,
    float drift_dt
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_atoms) return;

    float4 vi = vel_im[i];
    float4 fi = force_pe[i];
    float h = kick_dt * vi.w;
    float3 dv = make_float3(fi.x * h, fi.y * h, fi.z * h);
    float3 vn = make_float3(vi.x + dv.x, vi.y + dv.y, vi.z + dv.z);
    vel_im[i] = make_float4(vn.x, vn.y, vn.z, vi.w);
    if (mode == 1u) {
        old_pos_vir[i].x = (vi.w > 0.0f) ? (0.5f * dot3(dv, dv) / vi.w) : 0.0f;
        return;
    }
    // Zero `force_pe` right here for the Newton 3rd-law force kernel!
    force_pe[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (zero_vir != 0u) old_pos_vir[i].w = 0.0f;
    float4 pq = pos_q[i];
    float3 p = make_float3(
        pq.x - BOX_X * floorf(pq.x * INV_X),
        pq.y - BOX_Y * floorf(pq.y * INV_Y),
        pq.z - BOX_Z * floorf(pq.z * INV_Z)
    );
    pos_q[i] = make_float4(fmaf(vn.x, drift_dt, p.x), fmaf(vn.y, drift_dt, p.y), fmaf(vn.z, drift_dt, p.z), pq.w);
}

struct Bonds { float3 a, b, c; };

__device__ __forceinline__ float3 min_image_settle(float3 d) {
    float hx = 0.5f * BOX_X, hy = 0.5f * BOX_Y, hz = 0.5f * BOX_Z;
    return make_float3(
        d.x - BOX_X * ((d.x > hx ? 1.0f : 0.0f) - (d.x < -hx ? 1.0f : 0.0f)),
        d.y - BOX_Y * ((d.y > hy ? 1.0f : 0.0f) - (d.y < -hy ? 1.0f : 0.0f)),
        d.z - BOX_Z * ((d.z > hz ? 1.0f : 0.0f) - (d.z < -hz ? 1.0f : 0.0f))
    );
}

__device__ __forceinline__ void bond_change(Bonds q, float3 l, float inv_mo, float inv_mh, float3 &da, float3 &db) {
    float3 o = mul3(add3(mul3(q.a, l.x), mul3(q.b, l.y)), inv_mo);
    float3 h = mul3(q.c, inv_mh * l.z);
    da = sub3(add3(o, mul3(q.a, inv_mh * l.x)), h);
    db = add3(add3(o, mul3(q.b, inv_mh * l.y)), h);
}

__device__ __forceinline__ float3 settle_newton(Bonds q, Bonds n, float3 f, float inv_mo, float inv_mh) {
    float s = inv_mo + inv_mh;
    float3 r0 = make_float3(s * dot3(n.a, q.a), inv_mo * dot3(n.a, q.b), -inv_mh * dot3(n.a, q.c));
    float3 r1 = make_float3(inv_mo * dot3(n.b, q.a), s * dot3(n.b, q.b), inv_mh * dot3(n.b, q.c));
    float3 r2 = make_float3(-inv_mh * dot3(n.c, q.a), inv_mh * dot3(n.c, q.b), 2.0f * inv_mh * dot3(n.c, q.c));
    float3 c0 = cross3(r1, r2);
    float3 c1 = cross3(r2, r0);
    float3 c2 = cross3(r0, r1);
    float inv_det = __fdiv_rn(-1.0f, dot3(r0, c0));
    return mul3(add3(add3(mul3(c0, f.x), mul3(c1, f.y)), mul3(c2, f.z)), inv_det);
}

__device__ __forceinline__ void add_constraint(Bonds q, float3 l, float inv_mo, float inv_mh, float3 dv[3]) {
    dv[0] = sub3(dv[0], mul3(add3(mul3(q.a, l.x), mul3(q.b, l.y)), inv_mo));
    dv[1] = add3(dv[1], mul3(sub3(mul3(q.a, l.x), mul3(q.c, l.z)), inv_mh));
    dv[2] = add3(dv[2], mul3(add3(mul3(q.b, l.y), mul3(q.c, l.z)), inv_mh));
}

extern "C" __global__ void settle(
    float4 * __restrict__ pos_q,
    float4 * __restrict__ vel_im,
    float4 * __restrict__ force_pe,
    float4 * __restrict__ old_pos_vir,
    unsigned int n_items,
    unsigned int mode,
    unsigned int compute_vir,
    float pre_kick_dt,
    float post_kick_dt,
    float drift_dt,
    float inv_mo,
    float inv_mh,
    float d_oh2,
    float d_hh2
) {
    unsigned int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n_items) return;
    unsigned int io = first_atom(m);
    if (is_ion(m)) {
        float kick = (mode == 2u) ? (pre_kick_dt + post_kick_dt) : (mode == 1u ? pre_kick_dt : post_kick_dt);
        float4 vm = vel_im[io];
        float4 f = force_pe[io];
        float3 dv = make_float3(f.x * kick * vm.w, f.y * kick * vm.w, f.z * kick * vm.w);
        float3 v = make_float3(vm.x + dv.x, vm.y + dv.y, vm.z + dv.z);
        vel_im[io] = make_float4(v.x, v.y, v.z, vm.w);
        if (mode == 1u) {
            old_pos_vir[io].x = 0.5f * dot3(dv, dv) / vm.w;
        } else {
            force_pe[io] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 p = pos_q[io];
            p.x += BOX_X * ((p.x < 0.0f ? 1.0f : 0.0f) - (p.x >= BOX_X ? 1.0f : 0.0f));
            p.y += BOX_Y * ((p.y < 0.0f ? 1.0f : 0.0f) - (p.y >= BOX_Y ? 1.0f : 0.0f));
            p.z += BOX_Z * ((p.z < 0.0f ? 1.0f : 0.0f) - (p.z >= BOX_Z ? 1.0f : 0.0f));
            pos_q[io] = make_float4(p.x + v.x * drift_dt, p.y + v.y * drift_dt, p.z + v.z * drift_dt, p.w);
            if (compute_vir != 0u) old_pos_vir[io].w = 0.0f;
        }
        return;
    }

    float3 v[3], r[3], f_atom[3];
    float im[3];
    float3 f_m = (SITES == 4u) ? make_float3(force_pe[io + 3u].x, force_pe[io + 3u].y, force_pe[io + 3u].z) : make_float3(0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (unsigned int k = 0u; k < 3u; k++) {
        float4 vm = vel_im[io + k];
        float4 pq = pos_q[io + k];
        float4 ff = force_pe[io + k];
        v[k] = make_float3(vm.x, vm.y, vm.z);
        im[k] = vm.w;
        r[k] = make_float3(pq.x, pq.y, pq.z);
        float3 f = make_float3(ff.x, ff.y, ff.z);
        if (SITES == 4u) f = add3(f, mul3(f_m, (k == 0u) ? (1.0f - 2.0f * VSITE_A) : VSITE_A));
        f_atom[k] = f;
        if (mode != 1u) force_pe[io + k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (mode != 1u && SITES == 4u) force_pe[io + 3u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    Bonds q;
    q.a = min_image_settle(sub3(r[1], r[0]));
    q.b = min_image_settle(sub3(r[2], r[0]));
    q.c = sub3(q.b, q.a);

    if (mode != 0u) {
        float3 dv[3] = {
            mul3(f_atom[0], pre_kick_dt * im[0]),
            mul3(f_atom[1], pre_kick_dt * im[1]),
            mul3(f_atom[2], pre_kick_dt * im[2])
        };
        float3 wa = add3(sub3(v[1], v[0]), sub3(dv[1], dv[0]));
        float3 wb = add3(sub3(v[2], v[0]), sub3(dv[2], dv[0]));
        float3 l = settle_newton(q, q, make_float3(dot3(q.a, wa), dot3(q.b, wb), dot3(q.c, sub3(wb, wa))), inv_mo, inv_mh);
        add_constraint(q, l, inv_mo, inv_mh, dv);
        #pragma unroll
        for (unsigned int k = 0u; k < 3u; k++) v[k] = add3(v[k], dv[k]);

        float3 wsh = make_float3(
            BOX_X * ((r[0].x >= BOX_X ? 1.0f : 0.0f) - (r[0].x < 0.0f ? 1.0f : 0.0f)),
            BOX_Y * ((r[0].y >= BOX_Y ? 1.0f : 0.0f) - (r[0].y < 0.0f ? 1.0f : 0.0f)),
            BOX_Z * ((r[0].z >= BOX_Z ? 1.0f : 0.0f) - (r[0].z < 0.0f ? 1.0f : 0.0f))
        );
        #pragma unroll
        for (unsigned int k = 0u; k < 3u; k++) r[k] = sub3(r[k], wsh);
        if (mode == 1u) {
            #pragma unroll
            for (unsigned int k = 0u; k < 3u; k++) {
                vel_im[io + k] = make_float4(v[k].x, v[k].y, v[k].z, im[k]);
                pos_q[io + k].x = r[k].x; pos_q[io + k].y = r[k].y; pos_q[io + k].z = r[k].z;
            }
            if (SITES == 4u) {
                pos_q[io + 3u].x -= wsh.x; pos_q[io + 3u].y -= wsh.y; pos_q[io + 3u].z -= wsh.z;
            }
        }
    }

    float k_dt = (mode == 1u) ? pre_kick_dt : post_kick_dt;
    float3 dv[3] = {
        mul3(f_atom[0], k_dt * im[0]),
        mul3(f_atom[1], k_dt * im[1]),
        mul3(f_atom[2], k_dt * im[2])
    };
    float3 ua = mul3(add3(sub3(v[1], v[0]), sub3(dv[1], dv[0])), drift_dt);
    float3 ub = mul3(add3(sub3(v[2], v[0]), sub3(dv[2], dv[0])), drift_dt);
    float3 e0 = make_float3(0.5f * (dot3(q.a, q.a) - d_oh2), 0.5f * (dot3(q.b, q.b) - d_oh2), 0.5f * (dot3(q.c, q.c) - d_hh2));
    float3 l = make_float3(0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (unsigned int it = 0u; it < 4u; it++) {
        float3 da, db;
        bond_change(q, l, inv_mo, inv_mh, da, db);
        da = add3(da, ua); db = add3(db, ub);
        float3 dc = sub3(db, da);
        Bonds n = { add3(q.a, da), add3(q.b, db), add3(q.c, dc) };
        float3 f = make_float3(
            e0.x + dot3(q.a, da) + 0.5f * dot3(da, da),
            e0.y + dot3(q.b, db) + 0.5f * dot3(db, db),
            e0.z + dot3(q.c, dc) + 0.5f * dot3(dc, dc)
        );
        l = add3(l, settle_newton(q, n, f, inv_mo, inv_mh));
    }
    add_constraint(q, mul3(l, __fdiv_rn(1.0f, drift_dt)), inv_mo, inv_mh, dv);
    if (mode == 1u) {
        old_pos_vir[io].x = 0.5f * (dot3(dv[0], dv[0]) / inv_mo + (dot3(dv[1], dv[1]) + dot3(dv[2], dv[2])) / inv_mh);
        for (unsigned int k = 1u; k < SITES; k++) old_pos_vir[io + k].x = 0.0f;
        return;
    }
    #pragma unroll
    for (unsigned int k = 0u; k < 3u; k++) {
        v[k] = add3(v[k], dv[k]);
        r[k] = add3(r[k], mul3(v[k], drift_dt));
        vel_im[io + k] = make_float4(v[k].x, v[k].y, v[k].z, im[k]);
        pos_q[io + k].x = r[k].x; pos_q[io + k].y = r[k].y; pos_q[io + k].z = r[k].z;
        if (compute_vir != 0u) old_pos_vir[io + k].w = 0.0f;
    }
    if (SITES == 4u) {
        float3 rm = add3(r[0], mul3(add3(min_image_settle(sub3(r[1], r[0])), min_image_settle(sub3(r[2], r[0]))), VSITE_A));
        pos_q[io + 3u].x = rm.x; pos_q[io + 3u].y = rm.y; pos_q[io + 3u].z = rm.z;
    }
}

__device__ __forceinline__ void pme_add_packed64(float4 pq, unsigned long long *pme_q64, float q_fixed_scale, unsigned int site, unsigned int lx) {
    float q = pq.w;
    if (q == 0.0f) return;
    float sx = pq.x * INV_X, sy = pq.y * INV_Y, sz = pq.z * INV_Z;
    float ux = (sx - floorf(sx)) * (float)KX;
    float uy = (sy - floorf(sy)) * (float)KY;
    float uz = (sz - floorf(sz)) * (float)KZ;
    float ix0f = fminf(floorf(ux), (float)(KX - 1u));
    float iy0f = fminf(floorf(uy), (float)(KY - 1u));
    float iz0f = fminf(floorf(uz), (float)(KZ - 1u));

    unsigned int ix0 = (unsigned int)ix0f;
    unsigned int iy0 = (unsigned int)iy0f;
    unsigned int iz0 = (unsigned int)iz0f;

    float wx[4], wy[4], wz[4];
    bspline4_w(ux - ix0f, wx);
    bspline4_w(uy - iy0f, wy);
    bspline4_w(uz - iz0f, wz);

    bool odd = (iz0 & 1u) != 0u;
    unsigned int iz_pair[3];
    #pragma unroll
    for (unsigned int c = 0u; c < 3u; c++) {
        unsigned int iz = (iz0 & ~1u) + 2u * c;
        iz_pair[c] = (iz < KZ) ? iz : (iz - KZ);
    }

    float qscale = q * q_fixed_scale;
    unsigned int rot_a = site + (lx & 3u);
    unsigned int rot_b = site + ((lx >> 2u) & 3u);
    for (unsigned int aa = 0u; aa < 4u; aa++) {
        unsigned int a = (aa + rot_a) & 3u;
        unsigned int ix = ix0 + a;
        if (ix >= KX) ix -= KX;
        unsigned int ox = ix * KY;
        float qx = qscale * wx[a];
        #pragma unroll
        for (unsigned int bb = 0u; bb < 4u; bb++) {
            unsigned int b = (bb + rot_b) & 3u;
            unsigned int iy = iy0 + b;
            if (iy >= KY) iy -= KY;
            unsigned int oxy = (ox + iy) * KZ;
            float qxy = qx * wy[b];
            int v0 = __float2int_rn(qxy * wz[0]);
            int v1 = __float2int_rn(qxy * wz[1]);
            int v2 = __float2int_rn(qxy * wz[2]);
            int v3 = __float2int_rn(qxy * wz[3]);
            if (odd) {
                unsigned long long p0 = ((unsigned long long)(long long)v0 << 32);
                unsigned long long p1 = (unsigned long long)(long long)v1 + ((unsigned long long)(long long)v2 << 32);
                unsigned long long p2 = (unsigned long long)(long long)v3;
                if (p0) atomicAdd(&pme_q64[(oxy + iz_pair[0]) >> 1u], p0);
                if (p1) atomicAdd(&pme_q64[(oxy + iz_pair[1]) >> 1u], p1);
                if (p2) atomicAdd(&pme_q64[(oxy + iz_pair[2]) >> 1u], p2);
            } else {
                unsigned long long p0 = (unsigned long long)(long long)v0 + ((unsigned long long)(long long)v1 << 32);
                unsigned long long p1 = (unsigned long long)(long long)v2 + ((unsigned long long)(long long)v3 << 32);
                if (p0) atomicAdd(&pme_q64[(oxy + iz_pair[0]) >> 1u], p0);
                if (p1) atomicAdd(&pme_q64[(oxy + iz_pair[1]) >> 1u], p1);
            }
        }
    }
}

extern "C" __global__ void water_step(
    float4 * __restrict__ pos_q,
    float4 * __restrict__ vel_im,
    const float4 * __restrict__ force_pe,
    float4 * __restrict__ old_pos_vir,
    const uint4 * __restrict__ atom_meta,
    float4 * __restrict__ sorted_pos_q,
    const uint4 * __restrict__ sorted_meta,
    unsigned long long * __restrict__ pme_q64,
    const float * __restrict__ pme_phi,
    unsigned int * __restrict__ ls,
    const float4 * __restrict__ list_ref,
    unsigned int n_items,
    unsigned int mode,
    unsigned int compute_vir,
    float pre_kick_dt,
    float post_kick_dt,
    float drift_dt,
    float inv_mo,
    float inv_mh,
    float d_oh2,
    float d_hh2,
    float center_w,
    float steps_check,
    float move_max,
    float q_fixed_scale,
    float gather_scale
) {
    __shared__ float4 s_site[128];
    unsigned int id = threadIdx.x;
    unsigned int lx = id & 31u;
    unsigned int site = id >> 5u;
    unsigned int dst = blockIdx.x * 32u + lx;
    bool valid = dst < n_items;
    unsigned int item = valid ? sorted_meta[dst].x : 0u;
    unsigned int io = valid ? first_atom(item) : 0u;
    bool ion = valid && is_ion(item);
    bool has_site = valid && site < (ion ? 1u : SITES);

    if (has_site) {
        float4 f4 = force_pe[io + site];
        float3 f = make_float3(f4.x, f4.y, f4.z);
#if WATER_STEP_GATHER
        if (gather_scale != 0.0f) {
            float3 df = pme_force_eval(pos_q[io + site], pme_phi);
            f = make_float3(fmaf(gather_scale, df.x, f.x), fmaf(gather_scale, df.y, f.y), fmaf(gather_scale, df.z, f.z));
        }
#else
        (void)pme_phi;
        (void)gather_scale;
#endif
        s_site[id] = make_float4(f.x, f.y, f.z, 0.0f);
    }
    __syncthreads();

    if (valid && site == 0u) {
        if (ion) {
            float kick = (mode == 2u) ? (pre_kick_dt + post_kick_dt) : post_kick_dt;
            float4 f = s_site[lx];
            float4 vm = vel_im[io];
            float3 v = make_float3(fmaf(f.x, kick * vm.w, vm.x), fmaf(f.y, kick * vm.w, vm.y), fmaf(f.z, kick * vm.w, vm.z));
            vel_im[io] = make_float4(v.x, v.y, v.z, vm.w);
            float4 pq = pos_q[io];
            pq.x += BOX_X * ((pq.x < 0.0f ? 1.0f : 0.0f) - (pq.x >= BOX_X ? 1.0f : 0.0f));
            pq.y += BOX_Y * ((pq.y < 0.0f ? 1.0f : 0.0f) - (pq.y >= BOX_Y ? 1.0f : 0.0f));
            pq.z += BOX_Z * ((pq.z < 0.0f ? 1.0f : 0.0f) - (pq.z >= BOX_Z ? 1.0f : 0.0f));
            float4 np = make_float4(pq.x + v.x * drift_dt, pq.y + v.y * drift_dt, pq.z + v.z * drift_dt, pq.w);
            pos_q[io] = np;
            s_site[lx] = np;
            if (compute_vir != 0u) old_pos_vir[io].w = 0.0f;
        } else {
            float3 v[3], r[3], f_atom[3];
            float im[3];
            float3 f_site = (SITES == 4u) ? make_float3(s_site[lx + 96u].x, s_site[lx + 96u].y, s_site[lx + 96u].z) : make_float3(0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (unsigned int k = 0u; k < 3u; k++) {
                float4 vm = vel_im[io + k];
                float4 pq = pos_q[io + k];
                v[k] = make_float3(vm.x, vm.y, vm.z);
                im[k] = vm.w;
                r[k] = make_float3(pq.x, pq.y, pq.z);
                float4 sf = s_site[lx + 32u * k];
                float3 f = make_float3(sf.x, sf.y, sf.z);
                if (SITES == 4u) f = add3(f, mul3(f_site, (k == 0u) ? (1.0f - 2.0f * VSITE_A) : VSITE_A));
                f_atom[k] = f;
            }
            Bonds q;
            q.a = min_image_settle(sub3(r[1], r[0]));
            q.b = min_image_settle(sub3(r[2], r[0]));
            q.c = sub3(q.b, q.a);

            if (mode == 2u) {
                float3 dv[3] = {
                    mul3(f_atom[0], pre_kick_dt * im[0]),
                    mul3(f_atom[1], pre_kick_dt * im[1]),
                    mul3(f_atom[2], pre_kick_dt * im[2])
                };
                float3 wa = add3(sub3(v[1], v[0]), sub3(dv[1], dv[0]));
                float3 wb = add3(sub3(v[2], v[0]), sub3(dv[2], dv[0]));
                float3 l = settle_newton(q, q, make_float3(dot3(q.a, wa), dot3(q.b, wb), dot3(q.c, sub3(wb, wa))), inv_mo, inv_mh);
                add_constraint(q, l, inv_mo, inv_mh, dv);
                #pragma unroll
                for (unsigned int k = 0u; k < 3u; k++) v[k] = add3(v[k], dv[k]);

                float3 wsh = make_float3(
                    BOX_X * ((r[0].x >= BOX_X ? 1.0f : 0.0f) - (r[0].x < 0.0f ? 1.0f : 0.0f)),
                    BOX_Y * ((r[0].y >= BOX_Y ? 1.0f : 0.0f) - (r[0].y < 0.0f ? 1.0f : 0.0f)),
                    BOX_Z * ((r[0].z >= BOX_Z ? 1.0f : 0.0f) - (r[0].z < 0.0f ? 1.0f : 0.0f))
                );
                #pragma unroll
                for (unsigned int k = 0u; k < 3u; k++) r[k] = sub3(r[k], wsh);
            }

            float3 dv[3] = {
                mul3(f_atom[0], post_kick_dt * im[0]),
                mul3(f_atom[1], post_kick_dt * im[1]),
                mul3(f_atom[2], post_kick_dt * im[2])
            };
            float3 ua = mul3(add3(sub3(v[1], v[0]), sub3(dv[1], dv[0])), drift_dt);
            float3 ub = mul3(add3(sub3(v[2], v[0]), sub3(dv[2], dv[0])), drift_dt);
            float3 e0 = make_float3(0.5f * (dot3(q.a, q.a) - d_oh2), 0.5f * (dot3(q.b, q.b) - d_oh2), 0.5f * (dot3(q.c, q.c) - d_hh2));
            float3 l = make_float3(0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (unsigned int it = 0u; it < 4u; it++) {
                float3 da, db;
                bond_change(q, l, inv_mo, inv_mh, da, db);
                da = add3(da, ua); db = add3(db, ub);
                float3 dc = sub3(db, da);
                Bonds n = { add3(q.a, da), add3(q.b, db), add3(q.c, dc) };
                float3 f = make_float3(
                    e0.x + dot3(q.a, da) + 0.5f * dot3(da, da),
                    e0.y + dot3(q.b, db) + 0.5f * dot3(db, db),
                    e0.z + dot3(q.c, dc) + 0.5f * dot3(dc, dc)
                );
                l = add3(l, settle_newton(q, n, f, inv_mo, inv_mh));
            }
            add_constraint(q, mul3(l, __fdiv_rn(1.0f, drift_dt)), inv_mo, inv_mh, dv);
            #pragma unroll
            for (unsigned int k = 0u; k < 3u; k++) {
                v[k] = add3(v[k], dv[k]);
                r[k] = add3(r[k], mul3(v[k], drift_dt));
                vel_im[io + k] = make_float4(v[k].x, v[k].y, v[k].z, im[k]);
                float qk = pos_q[io + k].w;
                float4 np = make_float4(r[k].x, r[k].y, r[k].z, qk);
                pos_q[io + k] = np;
                s_site[lx + 32u * k] = np;
                if (compute_vir != 0u) old_pos_vir[io + k].w = 0.0f;
            }
            if (SITES == 4u) {
                float3 rm = add3(r[0], mul3(add3(min_image_settle(sub3(r[1], r[0])), min_image_settle(sub3(r[2], r[0]))), VSITE_A));
                float qm = pos_q[io + 3u].w;
                float4 npm = make_float4(rm.x, rm.y, rm.z, qm);
                pos_q[io + 3u] = npm;
                s_site[lx + 96u] = npm;
            }
        }
    }
    __syncthreads();

#if WATER_STEP_SPREAD
    if (has_site && q_fixed_scale > 0.0f) pme_add_packed64(s_site[id], pme_q64, q_fixed_scale, site, lx);
#else
    (void)pme_q64;
    (void)q_fixed_scale;
#endif
    float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (valid && site == 3u) {
        float4 po = s_site[lx];
        float4 p1 = ion ? make_float4(po.x, po.y, po.z, 0.0f) : s_site[lx + 32u];
        float4 p2 = ion ? make_float4(po.x, po.y, po.z, 0.0f) : s_site[lx + 64u];
        float qn = (SITES == 4u && !ion) ? s_site[lx + 96u].w : po.w;
        float3 ow = wrap_box3(make_float3(po.x, po.y, po.z));
        float3 d1 = min_image3(make_float3(p1.x - po.x, p1.y - po.y, p1.z - po.z));
        float3 d2 = min_image3(make_float3(p2.x - po.x, p2.y - po.y, p2.z - po.z));
        float3 dc = mul3(add3(d1, d2), center_w);
        float3 c = add3(ow, dc);
        unsigned int b = 4u * dst;
        float3 r1 = sub3(d1, dc), r2 = sub3(d2, dc);
        float site2 = fmaxf(dot3(dc, dc), fmaxf(dot3(r1, r1), dot3(r2, r2)));
        float4 prev = sorted_pos_q[b + 3u];
        float4 ref = list_ref[dst];
        m = check_disp(c, make_float3(prev.x, prev.y, prev.z), make_float3(ref.x, ref.y, ref.z), site2, steps_check, move_max, ls);
        sorted_pos_q[b] = make_float4(ow.x, ow.y, ow.z, qn);
        sorted_pos_q[b + 1u] = make_float4(ow.x + d1.x, ow.y + d1.y, ow.z + d1.z, p1.w);
        sorted_pos_q[b + 2u] = make_float4(ow.x + d2.x, ow.y + d2.y, ow.z + d2.z, p2.w);
        sorted_pos_q[b + 3u] = make_float4(c.x, c.y, c.z, ion ? (float)atom_meta[io].x : 0.0f);
    }
    write_max_warp(m, ls);
}

// =========================================================================
// CSVR thermostat and center-of-mass velocity removal (exact TwoSum)
// =========================================================================

__device__ __forceinline__ float2 two_sum(float2 a, float2 b) {
    float s = __fadd_rn(a.x, b.x);
    float t = __fsub_rn(s, a.x);
    float e = __fadd_rn(__fsub_rn(a.x, __fsub_rn(s, t)), __fsub_rn(b.x, t));
    float low = __fadd_rn(__fadd_rn(e, a.y), b.y);
    float hi = __fadd_rn(s, low);
    float rest = __fsub_rn(low, __fsub_rn(hi, s));
    return make_float2(hi, rest);
}

extern "C" __global__ void csvr_step(
    float4 * __restrict__ vel_im, float4 * __restrict__ old_pos_vir, float2 * __restrict__ csvr,
    unsigned int n_atoms, unsigned int mode, float root_c, float g, float h, float half_step
) {
    __shared__ float part[128];
    __shared__ float part_extra[128];
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int k = threadIdx.x;
    if (mode == 0u) {
        float e = 0.0f;
        if (i < n_atoms) {
            float4 vi = vel_im[i];
            if (vi.w > 0.0f) e = 0.5f * (vi.x * vi.x + vi.y * vi.y + vi.z * vi.z) / vi.w;
        }
        part[k] = e;
        part_extra[k] = (i < n_atoms) ? (half_step * old_pos_vir[i].x) : 0.0f;
        __syncthreads();
        if (k == 0u) {
            float2 s = make_float2(0.0f, 0.0f);
            float extra = 0.0f;
            for (unsigned int j = 0u; j < 128u; j++) { s = two_sum(s, make_float2(part[j], 0.0f)); extra += part_extra[j]; }
            csvr[2u + blockIdx.x] = s;
            old_pos_vir[blockIdx.x].y = extra;
        }
    } else if (mode == 1u) {
        if (k == 0u) {
            float2 s = make_float2(0.0f, 0.0f);
            unsigned int n = (n_atoms + 127u) / 128u;
            float extra = 0.0f;
            for (unsigned int j = 0u; j < n; j++) { s = two_sum(s, csvr[2u + j]); extra += old_pos_vir[j].y; }
            float full = s.x;
            float ke = full + extra;
            float a = 1.0f;
            if (ke > 0.0f) {
                float u = root_c + g / sqrtf(ke);
                a = sqrtf(u * u + h / ke);
                if (u < 0.0f) a = -a;
            }
            if (extra > 0.0f) a = (a < 0.0f ? -1.0f : 1.0f) * sqrtf(fmaxf(1.0f + (a - 1.0f) * (a + 1.0f) * (ke / full), 0.0f));
            float am = __fsub_rn(a, 1.0f), ap = __fadd_rn(a, 1.0f);
            float q = __fmul_rn(__fmul_rn(full, am), ap);
            csvr[0] = two_sum(csvr[0], make_float2(q, 0.0f));
            csvr[1] = make_float2(a, 0.0f);
        }
    } else if (i < n_atoms) {
        float a = csvr[1].x;
        float4 v = vel_im[i];
        vel_im[i] = make_float4(v.x * a, v.y * a, v.z * a, v.w);
    }
}

extern "C" __global__ void com_step(
    float4 * __restrict__ vel_im, float2 * __restrict__ com,
    unsigned int n_atoms, unsigned int mode, float inv_mass
) {
    __shared__ float3 part[128];
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int k = threadIdx.x;
    if (mode == 0u) {
        float3 p = make_float3(0.0f, 0.0f, 0.0f);
        if (i < n_atoms) {
            float4 vi = vel_im[i];
            if (vi.w > 0.0f) p = make_float3(vi.x / vi.w, vi.y / vi.w, vi.z / vi.w);
        }
        part[k] = p;
        __syncthreads();
        if (k < 3u) {
            float2 s = make_float2(0.0f, 0.0f);
            for (unsigned int j = 0u; j < 128u; j++) {
                float val = (k == 0u) ? part[j].x : ((k == 1u) ? part[j].y : part[j].z);
                s = two_sum(s, make_float2(val, 0.0f));
            }
            com[3u + 3u * blockIdx.x + k] = s;
        }
    } else if (mode == 1u) {
        if (k < 3u) {
            float2 s = make_float2(0.0f, 0.0f);
            unsigned int n = (n_atoms + 127u) / 128u;
            for (unsigned int j = 0u; j < n; j++) s = two_sum(s, com[3u + 3u * j + k]);
            com[k] = make_float2(s.x * inv_mass, 0.0f);
        }
    } else if (i < n_atoms) {
        float4 v = vel_im[i];
        vel_im[i] = make_float4(v.x - com[0].x, v.y - com[1].x, v.z - com[2].x, v.w);
    }
}

// =========================================================================
// Analysis pair sums over cluster half-list (every pair visited once!)
// =========================================================================

__device__ __forceinline__ void add_sum64(unsigned long long *sums, unsigned int k, float x) {
    long long q = llrintf(x * 1048576.0f);
    if (q != 0LL) atomicAdd(&sums[k], (unsigned long long)q);
}

__device__ __forceinline__ float angle_atan(float y, float x) {
    bool swap = y > fabsf(x);
    float t = swap ? (x / y) : (y / x);
    float a = fabsf(t);
    float base = 0.0f;
    if (a > 0.41421356f) { a = (a - 1.0f) / (a + 1.0f); base = 0.78539816f; }
    float z = a * a;
    float s = base + (((8.05374449538e-2f * z - 1.38776856032e-1f) * z + 1.99777106478e-1f) * z - 3.33329491539e-1f) * z * a + a;
    if (t < 0.0f) s = -s;
    if (swap) return 1.57079633f - s;
    return (x < 0.0f) ? (s + 3.14159265f) : s;
}

__device__ void analysis_planar(unsigned long long *sums, unsigned int n_slab, float z, float dz, float across, float along) {
    float w = BOX_Z / (float)n_slab;
    float lo = fminf(z, z + dz), hi = fmaxf(z, z + dz);
    int first = (int)floorf(lo / w), last = (int)floorf(hi / w);
    int n = (int)n_slab;
    float inv = (hi > lo) ? (1.0f / (hi - lo)) : 1.0f;
    for (int k = first; k <= last; k++) {
        float part = (first == last) ? 1.0f : (fminf(hi, (float)(k + 1) * w) - fmaxf(lo, (float)k * w)) * inv;
        unsigned int b = 3u + 2u * ((unsigned int)(k + 2 * n) % (unsigned int)n);
        add_sum64(sums, b, part * across);
        add_sum64(sums, b + 1u, part * along);
    }
}

__device__ void analysis_shells(unsigned long long *sums, unsigned int n_slab, unsigned int n_shell, float dr, float3 a, float3 d, float len, float force) {
    float3 u = mul3(d, 1.0f / len);
    float l1 = dot3(a, u), l2 = l1 + len;
    float3 cr = cross3(a, u);
    float p = sqrtf(dot3(cr, cr)), p2 = p * p;
    unsigned int start = 3u + 2u * n_slab;
    for (int half_line = 0; half_line < 2; half_line++) {
        float s = (half_line == 0) ? fmaxf(-l2, 0.0f) : fmaxf(l1, 0.0f);
        float s2 = (half_line == 0) ? -l1 : l2;
        if (s2 <= s) continue;
        unsigned int k = (unsigned int)(sqrtf(s * s + p2) / dr);
        while (k < n_shell && s < s2) {
            float edge = (float)(k + 1u) * dr;
            float cut2 = (edge - p) * (edge + p);
            float e = (cut2 > 0.0f) ? fminf(fmaxf(sqrtf(cut2), s), s2) : s;
            float t = p * angle_atan(p * (e - s), p2 + e * s);
            add_sum64(sums, start + 2u * k, force * t);
            add_sum64(sums, start + 2u * k + 1u, force * ((e - s) - t));
            s = e; k++;
        }
    }
}

__device__ void analysis_rings(unsigned long long *sums, unsigned int n_slab, unsigned int n_shell, unsigned int n_ring, float dr, float2 a, float2 d, float in_plane, float along) {
    unsigned int start = 3u + 2u * (n_slab + n_shell);
    float len = sqrtf(d.x * d.x + d.y * d.y);
    if (len < 1.0e-6f) {
        unsigned int k = (unsigned int)(sqrtf(a.x * a.x + a.y * a.y) / dr);
        if (k < n_ring) {
            add_sum64(sums, start + 3u * k, 0.5f * in_plane);
            add_sum64(sums, start + 3u * k + 1u, 0.5f * in_plane);
            add_sum64(sums, start + 3u * k + 2u, along);
        }
        return;
    }
    float inv = 1.0f / len;
    float l1 = (a.x * d.x + a.y * d.y) * inv, l2 = l1 + len;
    float p = fabsf(a.x * d.y - a.y * d.x) * inv, p2 = p * p;
    for (int half_line = 0; half_line < 2; half_line++) {
        float s = (half_line == 0) ? fmaxf(-l2, 0.0f) : fmaxf(l1, 0.0f);
        float s2 = (half_line == 0) ? -l1 : l2;
        if (s2 <= s) continue;
        unsigned int k = (unsigned int)(sqrtf(s * s + p2) / dr);
        while (k < n_ring && s < s2) {
            float edge = (float)(k + 1u) * dr;
            float cut2 = (edge - p) * (edge + p);
            float e = (cut2 > 0.0f) ? fminf(fmaxf(sqrtf(cut2), s), s2) : s;
            float t = p * angle_atan(p * (e - s), p2 + e * s);
            add_sum64(sums, start + 3u * k, in_plane * (e - s - t) * inv);
            add_sum64(sums, start + 3u * k + 1u, in_plane * t * inv);
            add_sum64(sums, start + 3u * k + 2u, along * (e - s) * inv);
            s = e; k++;
        }
    }
}

__device__ __forceinline__ float other_img(float x, float len) {
    return (x > 0.5f * len) ? -len : ((x < -0.5f * len) ? len : 0.0f);
}

extern "C" __global__ void analysis_pairs(
    const float4 * __restrict__ sorted_pos_q,
    const unsigned int * __restrict__ nlist_count,
    const unsigned int * __restrict__ nlist_idx,
    unsigned long long * __restrict__ sums,
    unsigned int n_atoms, unsigned int max_nbr,
    unsigned int n_slab, unsigned int n_shell, unsigned int n_ring,
    float rc2, float c6, float c12,
    float spline_rs2, float spline_rc, float spline_a, float spline_b,
    float dr, float shift_z, float center_x, float center_y, float center_z
) {
    unsigned int s = blockIdx.x * 32u + threadIdx.x;
    if (s >= n_atoms) return;
    float4 pi4 = sorted_pos_q[s];
    float3 pi = make_float3(pi4.x, pi4.y, pi4.z);
    float3 center = make_float3(center_x, center_y, center_z);
    float r_max = (float)max(n_shell, n_ring) * dr;
    unsigned int cnt = nlist_count[s];
    float3 virial = make_float3(0.0f, 0.0f, 0.0f);

    for (unsigned int k = threadIdx.y; k < cnt; k += 4u) {
#if ROW_MAJOR_NLIST
        unsigned int j = nlist_idx[(size_t)s * (size_t)max_nbr + (size_t)k];
#else
        (void)max_nbr;
        unsigned int j = nlist_idx[(size_t)k * (size_t)N_ITEMS_PAD + (size_t)s];
#endif
        if (j <= s) continue;
        float4 pj4 = sorted_pos_q[j];
        float3 pj = make_float3(pj4.x, pj4.y, pj4.z);
        float3 d = min_image3(sub3(pi, pj));
        float r2 = dot3(d, d);
        if (r2 >= rc2) continue;
        float inv_r2 = 1.0f / r2;
        float inv_r6 = inv_r2 * inv_r2 * inv_r2;
        float w = inv_r6 * fmaf(c12, inv_r6, -c6);
        if (LJ_SPLINE == 1u && r2 >= spline_rs2) {
            float r = sqrtf(r2);
            float x = r - spline_rc;
            w = -r * x * fmaf(3.0f * spline_b, x, 2.0f * spline_a);
        }
        float fac = w * inv_r2;
        float3 v = make_float3(d.x * d.x * fac, d.y * d.y * fac, d.z * d.z * fac);
        virial = add3(virial, v);
        if (n_slab > 0u) analysis_planar(sums, n_slab, pj.z + shift_z, d.z, v.x + v.y, v.z);
        if (n_shell + n_ring == 0u) continue;
        float3 a = min_image3(sub3(pj, center));
        float3 b = add3(a, d);
        float3 o = make_float3(other_img(b.x, BOX_X), other_img(b.y, BOX_Y), other_img(b.z, BOX_Z));
        if (n_shell > 0u) {
            float len = sqrtf(r2);
            for (unsigned int image = 0u; image < 8u; image++) {
                bool ux = (image & 1u) != 0u, uy = (image & 2u) != 0u, uz = (image & 4u) != 0u;
                if ((ux && o.x == 0.0f) || (uy && o.y == 0.0f) || (uz && o.z == 0.0f)) continue;
                float3 a1 = make_float3(a.x + (ux ? o.x : 0.0f), a.y + (uy ? o.y : 0.0f), a.z + (uz ? o.z : 0.0f));
                float3 mid = add3(a1, mul3(d, 0.5f));
                if (sqrtf(dot3(mid, mid)) - 0.5f * len < r_max) analysis_shells(sums, n_slab, n_shell, dr, a1, d, len, w / len);
            }
        }
        if (n_ring > 0u) {
            float len2 = sqrtf(d.x * d.x + d.y * d.y);
            for (unsigned int image = 0u; image < 4u; image++) {
                bool ux = (image & 1u) != 0u, uy = (image & 2u) != 0u;
                if ((ux && o.x == 0.0f) || (uy && o.y == 0.0f)) continue;
                float2 a1 = make_float2(a.x + (ux ? o.x : 0.0f), a.y + (uy ? o.y : 0.0f));
                float2 mid = make_float2(a1.x + 0.5f * d.x, a1.y + 0.5f * d.y);
                if (sqrtf(mid.x * mid.x + mid.y * mid.y) - 0.5f * len2 < r_max) {
                    analysis_rings(sums, n_slab, n_shell, n_ring, dr, a1, make_float2(d.x, d.y), v.x + v.y, v.z);
                }
            }
        }
    }
    if (virial.x != 0.0f) add_sum64(sums, 0u, virial.x);
    if (virial.y != 0.0f) add_sum64(sums, 1u, virial.y);
    if (virial.z != 0.0f) add_sum64(sums, 2u, virial.z);
}
