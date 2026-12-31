# list_check.py CLUSTER_RS OUT_MAIN: adds list_pairs() to the staged cluster.rs (never to the repository)
import sys
p=sys.argv[1]; s=open(p).read()
def method(W,T,step):
    fourth = W==8
    # i-cluster -> (cluster index, lane offset)
    ic = "(ci >> 1, (ci & 1) << 2)" if fourth else "(ci, 0usize)"
    bit = "a * 8 + k" if fourth else "a * 4 + k"
    one = "1u32" if fourth else "1u16"
    nc = "self.n_jclusters" if fourth else "self.n_clusters"
    return f'''
    /// Test code: all pairs in the cut-off that the force kernels use, by original index, and the positions.
    pub fn list_pairs(&self, rc2p: f64) -> (Vec<(u32, u32)>, Vec<[f64; 3]>) {{
        let mut out = Vec::new();
        let mut pos = vec![[0.0f64; 3]; self.n];
        let rc2 = rc2p as {T};
        for (s, &id) in self.orig_id.iter().enumerate() {{ if id != usize::MAX {{
            pos[id] = [self.x[s / {W}].0[s % {W}] as f64, self.y[s / {W}].0[s % {W}] as f64, self.z[s / {W}].0[s % {W}] as f64]; }} }}
        let mut add = |ia: usize, ib: usize| {{ assert!(ia != usize::MAX && ib != usize::MAX && ia != ib); out.push((ia.min(ib) as u32, ia.max(ib) as u32)); }};
        for c in 0..{nc} {{ for a in 0..{W} {{ for b in (a + 1)..{W} {{
            let (ia, ib) = (self.orig_id[c * {W} + a], self.orig_id[c * {W} + b]);
            if ia == usize::MAX || ib == usize::MAX {{ continue; }}
            if let Some(t) = self.topology.as_ref() {{ if t.is_excluded(ia, ib) {{ continue; }} }}
            let d = [self.x[c].0[a] - self.x[c].0[b], self.y[c].0[a] - self.y[c].0[b], self.z[c].0[a] - self.z[c].0[b]];
            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < rc2 {{ add(ia, ib); }}
        }} }} }}
        let mut tile = |ci: usize, sh: usize, cj: usize, mask: Option<u32>| {{
            let (c, off) = {ic};
            for a in 0..4usize {{ for k in 0..{W}usize {{
                if let Some(m) = mask {{ if m & (1u32 << ({bit})) == 0 {{ continue; }} }}
                let d = [self.x[c].0[off + a] + self.shift_x[sh] - self.x[cj].0[k], self.y[c].0[off + a] + self.shift_y[sh] - self.y[cj].0[k],
                         self.z[c].0[off + a] + self.shift_z[sh] - self.z[cj].0[k]];
                if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < rc2 {{ add(self.orig_id[c * {W} + off + a], self.orig_id[cj * {W} + k]); }}
            }} }}
        }};
        for &(ci, sh, js, je) in &self.inner_slabs {{ for p in js..je {{ tile(ci as usize, sh as usize, self.inner_j[p as usize] as usize, None); }} }}
        for &(ci, sh, cj, m) in &self.excl_tiles {{ tile(ci as usize, sh as usize, cj as usize, Some(m as u32)); }}
        out.sort_unstable();
        (out, pos)
    }}
'''
i64=s.index('impl ClusterSystemF64 {')+len('impl ClusterSystemF64 {'); s=s[:i64]+method(4,'f64',0)+s[i64:]
i32=s.index('impl ClusterSystemF32 {')+len('impl ClusterSystemF32 {'); s=s[:i32]+method(8,'f32',0)+s[i32:]
open(p,'w').write(s)
open(sys.argv[2],'w').write('''
use md::*;
use md::units::{Energy, Length, Mass, Time};
fn load(path: &str) -> (Vec<Vec3>, Vec<Vec3>, SimParams) {
    let t = std::fs::read_to_string(path).unwrap(); let mut l = t.lines();
    let mut h: Vec<f64> = l.next().unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
    // 12 columns: a box with three lengths. 10 columns: a cubic box.
    let side = if h.len() >= 12 { let b = Vec3::new(h[1], h[2], h[3]); h.drain(2..4); b } else { Vec3::cube(h[1]) };
    let (mut p, mut v) = (vec![], vec![]);
    for r in l { let f: Vec<f64> = r.split_whitespace().map(|x| x.parse().unwrap()).collect(); if f.len() < 6 { continue; }
        p.push(Vec3::new(f[0], f[1], f[2])); v.push(Vec3::new(f[3], f[4], f[5])); }
    assert_eq!(p.len(), h[0] as usize);
    (p, v, SimParams::new(Time(h[3]), side, Length(h[2]), Length(h[4]), Energy(h[5]), Mass(h[6])).ok().unwrap())
}
/// All pairs with r2 < rc2 + tol, with the flag "near the cut-off", on nt threads.
fn brute(pos: &[[f64; 3]], b: Vec3, rc2: f64, tol: f64, water: bool, nt: usize) -> Vec<(u32, u32, bool)> {
    let l = [b.x, b.y, b.z]; let n = pos.len(); let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all: Vec<(u32, u32, bool)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..nt).map(|_| s.spawn(|| { let mut o = vec![];
            loop { let b = next.fetch_add(64, std::sync::atomic::Ordering::Relaxed); if b >= n { break; }
                for i in b..(b + 64).min(n) { let a = pos[i]; for j in (i + 1)..n {
                    let mut r2 = 0.0; for k in 0..3 { let mut d = a[k] - pos[j][k]; d -= l[k] * (d / l[k]).round_ties_even(); r2 += d * d; }
                    if r2 < rc2 + tol && !(water && i / 3 == j / 3) { o.push((i as u32, j as u32, r2 > rc2 - tol)); } } } }
            o })).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect() });
    all.sort_unstable(); all
}
fn main() {
    let a: Vec<String> = std::env::args().collect(); // STATE lj|MODEL|MODEL:ION_PAIRS ENGINE THREADS CHUNK N_CHECKS
    let (p, v, par) = load(&a[1]); let water = a[2] != "lj"; let f32e = a[3] != "f64"; let nt: usize = a[4].parse().unwrap();
    let (chunk, checks): (usize, usize) = (a[5].parse().unwrap(), a[6].parse().unwrap());
    let n = p.len(); let mut sys = System::from_state_without_forces(p, v, par);
    // For 4-site water, a list can omit the pairs with no force. Thus the check uses only the pairs with a force.
    let mut four: Option<(Topology, Vec<f64>)> = None;
    if water { let mut name = a[2].split(':'); let model = WaterModel::from_name(name.next().unwrap()).unwrap();
        let ions: usize = name.next().map_or(0, |x| x.parse().unwrap()); let sites = model.spec().sites();
        let (t, q) = model.build_solution((n - 2 * ions) / sites, ions, par.cutoff);
        if sites == 4 { four = Some((t.clone(), q.clone())); }
        sys.install_topology_and_pme(t, q, PmeParams::auto_spacing(par.box_len, par.cutoff, 1e-5, KE_KJ_NM_MOL_E2, 0.12)); }
    // The default list buffers of md_sim.
    let (so, si) = if water { (0.35, 0.10) } else { (DEFAULT_SKIN_OUTER, DEFAULT_SKIN_INNER) };
    let mut e32 = if f32e { let e = ClusterSystemF32::from_system(&sys, so, si); Some(if a[3] == "mixed" { e.with_mixed_precision(&sys) } else { e }) } else { None };
    let mut e64 = if f32e { None } else { Some(ClusterSystemF64::from_system(&sys, so, si)) };
    let force = |i: u32, j: u32| match four.as_ref() { None => true, Some((t, q)) => { let (i, j) = (i as usize, j as usize);
        !t.is_excluded(i, j) && (q[i] * q[j] != 0.0 || t.c12_tab[t.atom_type_of[i] as usize * t.n_types() + t.atom_type_of[j] as usize] != 0.0) } };
    let rc2 = par.cutoff_sq; let tol = if f32e { 3.0e-5 } else { 1.0e-10 };
    let (mut pairs, mut miss, mut dbl, mut extra, mut edge) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for _ in 0..checks {
        let (mut lp, pos) = if let Some(e) = e32.as_mut() { e.run_nve_parallel(chunk, nt); e.list_pairs(rc2) } else { let e = e64.as_mut().unwrap(); e.run_nve_parallel(chunk, nt); e.list_pairs(rc2) };
        if std::env::var("SABOTAGE").is_ok() { lp.remove(1234); let d = lp[99]; lp.push(d); lp.sort_unstable(); }
        let mut b = brute(&pos, par.box_len, rc2, tol, water && four.is_none(), std::thread::available_parallelism().map_or(4, |c| (c.get() / 2).max(1)));
        lp.retain(|x| force(x.0, x.1)); b.retain(|x| force(x.0, x.1));
        for w in lp.windows(2) { if w[0] == w[1] { dbl += 1; } }
        let mut u = lp.clone(); u.dedup();
        let (mut i, mut j) = (0, 0);
        while i < u.len() || j < b.len() {
            if j == b.len() || (i < u.len() && u[i] < (b[j].0, b[j].1)) { extra += 1; i += 1; }
            else if i == u.len() || u[i] > (b[j].0, b[j].1) { if b[j].2 { edge += 1; } else { miss += 1; } j += 1; }
            else { i += 1; j += 1; } }
        pairs += u.len() as u64;
    }
    let st = if let Some(e) = e32.as_ref() { e.stats() } else { e64.as_ref().unwrap().stats() };
    println!("CPU LIST CHECK {} {} threads={nt} chunk={chunk} states={checks} pairs={pairs} missed={miss} double={dbl} not_a_pair={extra} at_cutoff_rounding={edge} outer_rebuilds={} inner_prunes={}", a[2], a[3], st.outer_rebuilds, st.inner_prunes);
}
''')
