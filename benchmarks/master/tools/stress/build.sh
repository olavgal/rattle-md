# build.sh REPO OUT: md_sim, md_gpu, SPIR-V, and the list checker of REPO
R=$1; O=$2; mkdir -p $O/spv; cd $R; export RUSTC_BOOTSTRAP=1; F=(--edition=2024 -C opt-level=3 -C codegen-units=1 -C target-cpu=native -C force-frame-pointers=yes -A warnings)
python3 -S -c "
import sys; sys.path.insert(0,'scripts'); import ci_check as c
md, sim = c.stage_rust_sources('$O/src', use_real_simd=True); print(md); print(sim)" > $O/paths || exit 1
MD=$(sed -n 1p $O/paths); SIM=$(sed -n 2p $O/paths); rm -rf $O/chk; mkdir -p $O/chk; cp -r $(dirname $MD) $O/chk/src
(python3 $3/list_check.py $O/chk/src/cluster.rs $O/chk/check.rs && mkdir -p $O/chk/l && rustc "${F[@]}" --crate-type=lib --crate-name=md $O/chk/src/lib.rs -o $O/chk/l/libmd.rlib && rustc "${F[@]}" --extern md=$O/chk/l/libmd.rlib $O/chk/check.rs -o $O/list_check && echo CHECKER) &
rustc "${F[@]}" --crate-type=lib --crate-name=md $MD -o $O/libmd.rlib && rustc "${F[@]}" --extern md=$O/libmd.rlib $SIM -o $O/md_sim && echo SIM || exit 1
if [ -z "$4" ]; then for f in gpu/shaders/*.comp; do glslc -O --target-env=vulkan1.1 $f -o $O/spv/$(basename $f .comp).spv || exit 1; done
rustc "${F[@]}" --crate-type=lib --crate-name=md_gpu --extern md=$O/libmd.rlib gpu/src/lib.rs -o $O/libmd_gpu.rlib -l vulkan && rustc "${F[@]}" --extern md=$O/libmd.rlib --extern md_gpu=$O/libmd_gpu.rlib gpu/src/main.rs -o $O/md_gpu -l vulkan && echo GPU; fi
wait
