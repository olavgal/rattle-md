#!/bin/bash
# Install the engines of the speed benchmark on one machine, without root.
# usage: setup_machine.sh BASE REPO [md ommgpu gmxd hoomd espresso rattle]
#   BASE: folder for the environments and builds; REPO: rattle-md working tree (env/, benchmarks/, md/, sim/).
#   md:       GROMACS 2026.3 mixed, LAMMPS 2025, OpenMM 8.6.1 (env/md-env-linux-64.txt, exact packages)
#   ommgpu:   OpenMM 8.6.1 for an older GPU driver (OMM_CUDA=version)
#   gmxd:     GROMACS 2026.3 double (conda-forge nompi_dblprec)
#   hoomd:    HOOMD-blue 7.2.2 (GPU build when nvidia-smi finds a GPU, else CPU build)
#   espresso: ESPResSo 5.0.2 from source with the RATTLE patch (espresso_rattlefix.py), conda-forge compilers
#             and libraries, release build, -march=native
#   rattle:   md_sim and md_gpu of REPO (benchmarks/bench_gpu.py build_gpu: real SIMD, SPIR-V shaders)
set -e
B=$(readlink -f "$1"); R=$(readlink -f "$2"); shift 2
PARTS=${*:-"md gmxd hoomd espresso rattle"}
export MAMBA_ROOT_PREFIX=$B/mamba
MM=$B/bin/micromamba
J=${JOBS:-4}
mkdir -p "$B/envs" "$B/logs" "$B/src"
say() { echo "[$(date +%T)] $*"; }

for part in $PARTS; do
  case $part in
  md)
    [ -x "$B/envs/md/bin/gmx" ] || nice -n 5 $MM create -y -q -p "$B/envs/md" --file "$R/env/md-env-linux-64.txt"
    say "md: $("$B/envs/md/bin/python" -c 'import openmm as m; print("OpenMM", m.__version__, [m.Platform.getPlatform(i).getName() for i in range(m.Platform.getNumPlatforms())])')"
    ;;
  ommgpu)
    # OpenMM for the GPU rows when the driver is older than the CUDA compiler of the md environment:
    # OMM_CUDA gives the CUDA version that the driver supports (nvidia-smi), for example 13.0.
    [ -x "$B/envs/ommgpu/bin/python" ] || nice -n 5 $MM create -y -q -p "$B/envs/ommgpu" -c conda-forge \
      openmm=8.6.1 "cuda-version=${OMM_CUDA:?set OMM_CUDA}" python=3.12 numpy
    say "ommgpu: $("$B/envs/ommgpu/bin/python" -c 'import openmm as m; print(m.__version__)')"
    ;;
  gmxd)
    [ -x "$B/envs/gmxd/bin/gmx_d" ] || nice -n 5 $MM create -y -q -p "$B/envs/gmxd" -c conda-forge "gromacs=2026.3=nompi_dblprec*"
    say "gmxd: $("$B/envs/gmxd/bin/gmx_d" --version 2>/dev/null | grep -E '^Precision')"
    ;;
  hoomd)
    if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then build="gpu_py313*"; else build="cpu_py313*"; fi
    [ -x "$B/envs/hoomd/bin/python" ] || nice -n 5 $MM create -y -q -p "$B/envs/hoomd" -c conda-forge "hoomd=7.2.2=$build" python=3.13 numpy
    say "hoomd: $("$B/envs/hoomd/bin/python" -c 'import hoomd; print(hoomd.version.version, "gpu" if hoomd.version.gpu_enabled else "cpu")')"
    ;;
  espresso)
    [ -x "$B/envs/espbuild/bin/cmake" ] || nice -n 5 $MM create -y -q -p "$B/envs/espbuild" -c conda-forge \
      python=3.12 numpy scipy cython cmake make cxx-compiler c-compiler mpich "libboost-mpi=1.93=mpi_mpich*" \
      libboost-devel "fftw=*=mpi_mpich*" pkg-config
    S=$B/src/espresso-rattlefix
    if [ ! -d "$S" ]; then
      curl -sL https://github.com/espressomd/espresso/archive/refs/tags/5.0.2.tar.gz | tar -xz -C "$B/src"
      mv "$B/src/espresso-5.0.2" "$S"
      "$B/envs/espbuild/bin/python" "$R/benchmarks/master/tools/espresso_rattlefix.py" "$S"
    fi
    O=$B/build-espresso-rattlefix
    PATH=$B/envs/espbuild/bin:$PATH cmake -S "$S" -B "$O" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS="-march=native" -DCMAKE_C_FLAGS="-march=native" -DCMAKE_PREFIX_PATH="$B/envs/espbuild" \
      -DPython_EXECUTABLE="$B/envs/espbuild/bin/python" \
      -DESPRESSO_BUILD_WITH_WALBERLA=OFF -DESPRESSO_BUILD_WITH_CUDA=OFF -DESPRESSO_BUILD_WITH_HDF5=OFF \
      -DESPRESSO_BUILD_WITH_GSL=OFF -DESPRESSO_BUILD_WITH_SCAFACOS=OFF -DESPRESSO_BUILD_WITH_FFTW=ON \
      -DESPRESSO_BUILD_WITH_PYTHON=ON -DESPRESSO_BUILD_WITH_STOKESIAN_DYNAMICS=OFF -DESPRESSO_BUILD_WITH_NLOPT=OFF \
      -DESPRESSO_BUILD_WITH_SHARED_MEMORY_PARALLELISM=OFF > "$B/logs/espresso_cmake.log" 2>&1
    PATH=$B/envs/espbuild/bin:$PATH nice -n 10 cmake --build "$O" -j "$J" > "$B/logs/espresso_build.log" 2>&1
    say "espresso: $(PATH=$B/envs/espbuild/bin:$PATH "$O/pypresso" -c 'import espressomd; print(espressomd.__file__)' 2>&1 | tail -1)"
    ;;
  rattle)
    out=$(cd "$R" && "$B/envs/md/bin/python" -c "import sys; sys.path.insert(0, 'benchmarks'); import bench_gpu; print(*bench_gpu.build_gpu())")
    say "rattle: $out"
    ;;
  esac
done
say "SETUP DONE: $PARTS"
