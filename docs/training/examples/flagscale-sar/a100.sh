# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Select a single allocated A100}"
exec bash "$(dirname "$0")/run.sh" nvidia
