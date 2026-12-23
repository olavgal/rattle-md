# drift.sh: 2 ns NVE, 3 start states at 240 K and at 300 K: cluster-f32, --precision mixed (two CPU runs at the same time) and md_gpu
W=/tmp/mdstress; cd $W; B=$W/b; A=3.470459193712083; mkdir -p drift; N=1000000
WA="--water spce --cutoff 0.9 --pme-grid 32 --pme-alpha $A --comm-every 0 --equil 0 --dt 0.002 --steps $N --print-every 500"
cpu() { local cs=$1 t=$2; shift 2; for j in "$@"; do set -- ${j//:/ }; local x=""; [ $2 = mixed ] && x="--precision mixed"; taskset -c $cs $B/md_sim $WA --load-state st/$1.state --engine cluster-f32 $x --threads $t > drift/$2_$1.txt 2>&1; echo "[$(date +%T)] $2 $1 $(tail -1 drift/$2_$1.txt | cut -c1-120)"; done; }
cpu 0-2 3 cold_1:f32 cold_2:f32 cold_3:f32 ctrl_1:f32 ctrl_2:f32 ctrl_3:f32 &
cpu 4-6 3 cold_1:mixed cold_2:mixed cold_3:mixed ctrl_1:mixed ctrl_2:mixed ctrl_3:mixed &
for s in cold_1 cold_2 cold_3 ctrl_1 ctrl_2 ctrl_3; do taskset -c 7 $B/md_gpu --spv-dir $B/spv $WA --load-state st/$s.state > drift/gpu_$s.txt 2>&1; echo "[$(date +%T)] gpu $s $(tail -1 drift/gpu_$s.txt)"; done
wait; echo DRIFT DONE
