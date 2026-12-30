# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
set -euo pipefail
vendor=${1:?thead or nvidia}
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$PWD/observer/inference:$PWD" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export FLAGSCALE_DEVICE=cuda FS_PLATFORM=cuda FLAGOS_USE_FLAGGEMS=false
unset RANK WORLD_SIZE LOCAL_RANK P0_BOUNDARY_CHECK PYTHONOPTIMIZE
for path in results raw tables; do [[ ! -e $path ]] || { echo "Use a fresh directory: $path exists"; exit 1; }; done
mkdir results
exec > >(tee results/console.log) 2>&1
(cd observer && sha256sum --quiet -c "$here/observer.sha256")
sha256sum -c "$here/raw.sha256"
python3 - "$vendor" <<'PY'
import torch,flagprof,omegaconf,numpy,pandas,yaml,sys
from pathlib import Path
from flagprof.training import profile,schedule
assert Path(flagprof.__file__).resolve().parent==Path('observer/inference/flagprof').resolve()
assert torch.cuda.device_count()==1 and {'nvidia':'A100','thead':'ZW810E'}[sys.argv[1]] in torch.cuda.get_device_name(0)
print(torch.cuda.get_device_properties(0),torch.__version__,torch.version.cuda,flagprof.__file__,numpy.__version__,pandas.__version__)
print('matmul precision',torch.get_float32_matmul_precision(),'tf32',torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
PY
if [[ ! -e data ]]; then
mkdir data
python3 examples/rec/prepare_lightgcn.py --dataset gowalla --raw gowalla0 --output data/gowalla_lightgcn
python3 -m zipfile -e ml-20m.zip raw
python3 examples/ads/prepare_movielens20m_din.py --raw raw/ml-20m --output data/movielens_20m_din
fi
sha256sum data/*/*.npz > results/processed.sha256
sha256sum -c "$here/processed.sha256"
for m in rec ads; do
  prefix=lc
  if [[ $m == ads ]]; then prefix=din; fi
  for i in 2 3 4; do
    for mode in prof base; do
      python3 -u "$here/p0.py" "$m" "$vendor" "$prefix$i-$mode"
    done
  done
done
bash "$here/summarize.sh" results
