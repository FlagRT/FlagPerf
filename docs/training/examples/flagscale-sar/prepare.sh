# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${FLAGPERF:?Specify local FlagPerf Git repository}"
base=d13246dbf9b61cf95502798ae770e39127b1df8d
git -C "$FLAGPERF" cat-file -e "$base^{commit}" || { echo "Fetch full feat/training-profile-1229 history before preparing" >&2; exit 1; }
mkdir observer
git -c core.autocrlf=false -C "$FLAGPERF" archive "$base" inference/flagprof | tar -x -C observer
(cd observer && sha256sum --quiet -c "$here/observer.sha256")
