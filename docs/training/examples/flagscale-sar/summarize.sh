# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${1:-results}
mkdir tables
"${PYTHON:-python3}" "$here/analyze.py" "$root" tables/LightGCN lc2 lc3 lc4
"${PYTHON:-python3}" "$here/analyze.py" "$root" tables/DIN din2 din3 din4
"${PYTHON:-python3}" "$here/nesting.py" "$root" LightGCN DIN
"${PYTHON:-python3}" "$here/unlinked.py" "$root" din2 din3 din4
