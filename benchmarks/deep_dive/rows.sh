# The time of a step and of a row of the log, and runs with the default options, for two versions. Usage: rows.sh OLD NEW STATES
S=$3; w="--water spce --cutoff 0.9 --pme-alpha 3.470459193712083 --equil 0"
t() { taskset -c $1 $2/md_sim "${@:3}" | grep -oE 'wall_s=[0-9.]*' | cut -d= -f2; }
for sys in b3k b24k lj4k lj32k; do
  case $sys in b3k) A="$w --load-state $S/b3k.state --pme-grid 32,32,32"; n=2000; p=20 ;; b24k) A="$w --load-state $S/b24k.state --pme-grid 64,64,64"; n=300; p=10 ;;
   lj4k) A="--cells 10 --density 0.7 --temp 2 --equil 100"; n=8000; p=40 ;; lj32k) A="--cells 20 --density 0.7 --temp 2 --equil 50"; n=1000; p=10 ;; esac
  for e in cluster-f32 cluster-f64; do for c in 0 0-3 0-7; do case $c in 0) th=1 ;; 0-3) th=4 ;; *) th=8 ;; esac
    for r in 1 2 3; do for v in $1 $2; do
      echo "ROW $sys $e $th $v $r $n $p $(t $c $v $A --engine $e --threads $th --steps $n --comm-every 0 --print-every $n) $(t $c $v $A --engine $e --threads $th --steps $n --comm-every 0 --print-every $p) $(t $c $v $A --engine $e --threads $th --steps $n --print-every $n) $(t $c $v $A --engine $e --threads $th --steps $n --print-every 100)"
    done; done; done; done; done
