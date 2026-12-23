# prep.sh: build, equilibrated states, list checks (CPU and GPU)
W=/tmp/mdstress; cd $W; A=3.470459193712083; PY=/tmp/mdbench/envs/md/bin/python; GMX=/tmp/mdbench/gmx-cuda/bin/gmx
say() { echo "[$(date +%T)] $*"; }
bash build.sh $W/repo $W/b $W || exit 1; say built
mkdir -p st tmp; B=$W/b; MS=$W/repo/benchmarks/master
cp $MS/states/lj4000_s1.state st/ctrl_lj4k.state; cp /tmp/mdr2/states/lj_2x.state st/ctrl_lj32k.state
# hot dense LJ: FCC start, 6000 steps with the thermostat
(taskset -c 0 $B/md_sim --cells 10 --density 0.85 --temp 4.0 --dt 0.005 --equil 6000 --tau 0.2 --steps 0 --print-every 6000 --seed 7 --dump-state st/hot4k.state > tmp/hot4k.log 2>&1) &
(taskset -c 1 $B/md_sim --cells 20 --density 0.85 --temp 4.0 --dt 0.005 --equil 3000 --tau 0.2 --steps 0 --print-every 3000 --seed 7 --dump-state st/hot32k.state > tmp/hot32k.log 2>&1) &
# cold water: scale the 300 K box to 0.985 g/cm3, 5 ns at 240 K with GROMACS (v-rescale)
cat > cold.py <<PY
import sys,os,re; sys.path.insert(0,'$MS/tools'); import cmplib as C, numpy as np
if sys.argv[1]=='in':
    m,p,v,_=C.load_state('$MS/states/spce1000_s1.state'); L=m['L']; p=C.whole(p,L); mass=1000*18.0154
    L2=(mass/6.02214076e23/0.985*1e21)**(1/3); w=np.array([15.9994,1.008,1.008]); w/=w.sum()
    com=(p.reshape(-1,3,3)*w[None,:,None]).sum(1); p=(p.reshape(-1,3,3)+(com*(L2/L-1))[:,None,:]).reshape(-1,3); m['L']=L2
    C.gmx_water_files('tmp/cold',m,p,v*(240/300)**.5,2500000,50000,pme_grid=32,nstlist=100)
    s=open('tmp/cold/run.mdp').read(); s=re.sub(r'(?m)^integrator .*','integrator = md',s); s=re.sub(r'(?m)^verlet-buffer.*','verlet-buffer-tolerance = 0.005',s); s=re.sub(r'(?m)^rlist .*\n','',s)
    s=re.sub(r'(?m)^tcoupl .*','tcoupl = v-rescale\ntc-grps = System\ntau-t = 1.0\nref-t = 240\nld-seed = 11',s); s=re.sub(r'(?m)^comm-mode .*','comm-mode = Linear',s); open('tmp/cold/run.mdp','w').write(s)
else:
    m,_,_,_=C.load_state('$MS/states/spce1000_s1.state'); t=open('tmp/cold/end.g96').read()
    f=lambda k: np.array([[float(x) for x in l[24:].split()] for l in t.split(k+'\n')[1].split('END')[0].strip('\n').split('\n')])
    p,v=f('POSITION'),f('VELOCITY'); m['L']=float(t.split('BOX\n')[1].split()[0]); m['header'][1]=repr(m['L']); C.write_state('tmp/cold_raw.state',m,p,v,np.tile([-.8476,.4238,.4238],1000))
PY
$PY cold.py in && cd tmp/cold && $GMX grompp -f run.mdp -c conf.g96 -p topol.top -o run.tpr -maxwarn 5 > g.log 2>&1 && taskset -c 2 $GMX mdrun -s run.tpr -deffnm run -ntmpi 1 -ntomp 1 -nb gpu -pme gpu -update gpu -c end.g96 > m.log 2>&1; cd $W
grep -E 'Performance' tmp/cold/run.log; $PY cold.py out || exit 1
WA="--water spce --cutoff 0.9 --pme-grid 32 --pme-alpha $A --equil 0"
cont() { taskset -c 4-7 $B/md_sim $WA --load-state $1 --dt 0.002 --steps $3 --print-every 100 --comm-every 100 --engine cluster-f32 --precision mixed --threads 4 --dump-final $2; }
cont tmp/cold_raw.state tmp/c0.state 50000 > tmp/c0.log 2>&1; grep summary tmp/c0.log
# move the mean temperature to 240 K: dE = Cv dT, Cv = 75 J/K/mol of water; two passes
$PY - <<PY
import re,sys; sys.path.insert(0,'$MS/tools'); import cmplib as C
for a,b in (('c0','c1r'),):
    T=float(re.search(r'<T\*>=([0-9.]+)',open('tmp/c0.log').read()).group(1)); m,p,v,q=C.load_state('tmp/c0.state')
    ke=m['ke']; f=(1+75.0*(240-T)/ke)**.5; C.write_state('tmp/c1r.state',m,p,v*f,q[:,9]); print('mean T',T,'factor',f)
PY
cont tmp/c1r.state st/cold_1.state 50000 > tmp/c1.log 2>&1; grep summary tmp/c1.log
cont st/cold_1.state st/cold_2.state 50000 > tmp/c2.log 2>&1; cont st/cold_2.state st/cold_3.state 50000 > tmp/c3.log 2>&1; grep summary tmp/c2.log tmp/c3.log
cp $MS/states/spce1000_s1.state st/ctrl_1.state; cont st/ctrl_1.state st/ctrl_2.state 50000 > tmp/k2.log 2>&1; cont st/ctrl_2.state st/ctrl_3.state 50000 > tmp/k3.log 2>&1; grep summary tmp/k2.log tmp/k3.log
wait; say states; tail -2 tmp/hot4k.log tmp/hot32k.log; ls -la st
for s in hot4k hot32k; do $B/md_sim --load-state st/$s.state --equil 0 --steps 4000 --print-every 20 --engine cluster-f32 --threads 8 | grep -E 'summary|Cluster' ; done
# ---- list checks
mkdir -p out; : > out/list_check.txt; ck() { $B/list_check "$@" | tee -a out/list_check.txt; }
echo "sabotage: $(SABOTAGE=1 $B/list_check st/hot4k.state lj f32 1 1 5)"
for e in f32 f64; do ck st/hot4k.state lj $e 1 1 200; ck st/hot4k.state lj $e 4 7 200; done
for e in f32 mixed f64; do ck st/cold_1.state spce $e 4 7 200; done
ck st/hot32k.state lj f32 4 1 200; ck st/hot32k.state lj f32 4 7 100; ck st/hot32k.state lj f64 4 1 60; say cpuchecks
gc() { l=$1; shift; taskset -c 0 $B/md_gpu --spv-dir $B/spv --comm-every 0 --equil 0 "$@" 2>&1 | grep -E 'LIST|fail|error' | sed "s/^/GPU $l /" | tee -a out/list_check.txt; }
gc hot4k --load-state st/hot4k.state --check-list 200; gc hot32k --load-state st/hot32k.state --check-list 200
gc cold --water spce --cutoff 0.9 --pme-grid 32 --pme-alpha $A --load-state st/cold_1.state --check-list 200
echo PREP DONE; say end
