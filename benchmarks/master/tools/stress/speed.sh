# speed.sh: speed of all engines in each case directory; list intervals; list buffers
W=/tmp/mdstress; cd $W; B=$W/b; A=3.470459193712083; PY=/tmp/mdbench/envs/md/bin/python; say() { echo "[$(date +%T)] $*"; }; mkdir -p out
MS=$W/repo/benchmarks/master
mk() { # CASE BENCH STATE: a copy of the tools with the state of the case at the place of the usual state
  local d=$W/case/$1; rm -rf $d; mkdir -p $d/states $d/work; cp -r $MS/tools $d/tools
  local f=spce1000_s1.state; [ $2 = lj ] && f=lj4000_s1.state; cp $W/st/$3.state $d/states/$f
  sed -i "s/^SYSTEMS = .*/SYSTEMS = [(\"$2\", 1)]/" $d/tools/gpu_bench.py; sed -i "s/for bench in (\"lj\", \"spce\", \"spcfw\")/for bench in (\"$2\",)/" $d/tools/speed_bench.py
  [ -n "$4" ] && sed -i 's/^verlet-buffer-tolerance  = -1/verlet-buffer-tolerance  = 0.005/; s/^rlist .*$/; rlist from the tolerance/' $d/tools/cmplib.py
  $PY - <<PY
import json
g=json.load(open("/tmp/mdbench/285_gpu.json")); g.update(md_gpu="$B/md_gpu",spv="$B/spv",work="$d/work",out="$W/out/gpu_$1.jsonl",scaling_states="$d/states"); json.dump(g,open("$d/gpu.json","w"))
c=json.load(open("$MS/tools/machines/285.json")); c.update(md_sim="$B/md_sim",md_gpu="$B/md_gpu",spv="$B/spv",work="$d/work",out="$W/out/cpu_$1.jsonl"); c.pop("openmm_gpu_platform"); json.dump(c,open("$d/cpu.json","w"))
PY
  grep -c "$2" $d/tools/gpu_bench.py > /dev/null; }
mk cold spce cold_1; mk ctrl_spce spce ctrl_1; mk hot4k lj hot4k; mk ctrl_lj4k lj ctrl_lj4k; mk hot32k lj hot32k; mk ctrl_lj32k lj ctrl_lj32k
mk hot4k_auto lj hot4k auto; mk hot32k_auto lj hot32k auto; mk ctrl_lj4k_auto lj ctrl_lj4k auto; mk cold_auto spce cold_1 auto; mk ctrl_spce_auto spce ctrl_1 auto
rm -f out/gpu_*.jsonl out/cpu_*.jsonl
for c in cold ctrl_spce hot4k ctrl_lj4k hot32k ctrl_lj32k; do cd $W/case/$c/tools
  $PY gpu_bench.py ../gpu.json speed rattle-vulkan gromacs-lf gromacs-vv openmm-single openmm-mixed; say gpu $c
  $PY speed_bench.py ../cpu.json "rattle cluster-f32" "rattle cluster-f32 mixed" "rattle cluster-f64" "GROMACS mixed" "GROMACS double" "OpenMM CPU"; say cpu $c; done
for c in hot4k_auto hot32k_auto ctrl_lj4k_auto cold_auto ctrl_spce_auto; do cd $W/case/$c/tools; $PY speed_bench.py ../cpu.json "GROMACS mixed"; grep -hE 'rlist|Changing|buffer' ../work/gmx_gmx_*/speed.log | sort | uniq | head -5; done; say auto
cd $W; : > out/lists.txt; : > out/skins.txt
wa() { case $1 in cold*|ctrl_1) echo "--water spce --cutoff 0.9 --pme-grid 32 --pme-alpha $A";; esac; }
for s in cold_1 ctrl_1 hot4k ctrl_lj4k hot32k ctrl_lj32k; do n=20000; case $s in *32k) n=4000;; esac
  for e in "cluster-f32" "cluster-f64"; do echo "cpu $s $e steps=$n $(taskset -c 0-3 $B/md_sim $(wa $s) --comm-every 0 --load-state st/$s.state --equil 0 --steps $((n/2)) --print-every $((n/2)) --engine $e --threads 4 | grep -E '^# Cluster')" | sed "s/steps=$n/steps=$((n/2))/" >> out/lists.txt; done
  echo "gpu $s $(taskset -c 0 $B/md_gpu --spv-dir $B/spv --comm-every 0 $(wa $s) --load-state st/$s.state --equil 0 --steps $n --print-every $n 2>&1 | grep -oE 'skin=.*nstlist=[0-9]+|Pair list.*' | tr '\n' ' ')" >> out/lists.txt; done; cat out/lists.txt; say lists
wall() { grep -oE 'wall_s=[0-9.]+' | cut -d= -f2; }
for r in 1 2 3; do for s in cold_1 ctrl_1; do
  for o in 0.15 0.20 0.25 0.35 0.45; do for i in 0.04 0.06 0.08 0.10 0.13; do echo "cpu $s $o $i $r $(taskset -c 0-3 $B/md_sim $(wa $s) --comm-every 0 --load-state st/$s.state --equil 0 --steps 2000 --print-every 2000 --engine cluster-f32 --threads 4 --skin-outer $o --skin-inner $i | wall)"; done; done
  for k in 0.04 0.055 0.07 0.085 0.1 0.112 0.13 0.15; do for n in 1 2 3; do echo "gpu $s $k $n $r $(taskset -c 0 $B/md_gpu --spv-dir $B/spv --comm-every 0 $(wa $s) --load-state st/$s.state --equil 0 --steps 5000 --print-every 5000 --skin $k --nstlist $n 2>&1 | wall)"; done; done; done
 for s in hot4k ctrl_lj4k; do for k in 0.3 0.45 0.63 0.8 1.0; do for n in 1 2 4; do echo "gpu $s $k $n $r $(taskset -c 0 $B/md_gpu --spv-dir $B/spv --comm-every 0 --load-state st/$s.state --equil 0 --steps 10000 --print-every 10000 --skin $k --nstlist $n 2>&1 | wall)"; done; done; done
done > out/skins.txt; say skins; echo SPEED DONE
