W=/tmp/mdstress; cd $W; PY=/tmp/mdbench/envs/md/bin/python; c=ctrl_lj32k_auto; d=$W/case/$c
rm -rf $d; mkdir -p $d/work; cp -r case/hot32k_auto/tools $d/; mkdir $d/states; cp st/ctrl_lj32k.state $d/states/lj4000_s1.state; sed 's/hot32k_auto/ctrl_lj32k_auto/g' case/hot32k_auto/cpu.json > $d/cpu.json
cd $d/tools; $PY speed_bench.py ../cpu.json "GROMACS mixed"
for s in hot4k:lj hot32k:lj; do for v in "0.45 4" "0.63 4" "0.8 4" "0.45 3" "0.63 3"; do set -- $v; for r in 1 2 3; do echo "gpu ${s%:*} $1 $2 $r $(taskset -c 0 $W/b/md_gpu --spv-dir $W/b/spv --comm-every 0 --load-state $W/st/${s%:*}.state --equil 0 --steps 10000 --print-every 10000 --skin $1 --nstlist $2 2>&1 | grep -oE 'wall_s=[0-9.]+|[0-9]+ new lists, [0-9]+ errors' | tr '\n' ' ')"; done; done; done > $W/out/hotskins.txt
echo EXTRA DONE
