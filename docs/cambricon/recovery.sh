# Source from a validation driver after setting ROOT. Never remove lock files.
recover_orphans() {
  sudo -n python3 -I -B "$ROOT/base/vendors/cambricon/recovery.py" --apply || {
    echo "FlagPerf recovery incomplete; inspect the recovery journal before retrying" >&2
    exit 1
  }
}
recover_orphans
trap 'recover_orphans' EXIT

# Aggregate independent stages. A later success or partial result cannot
# erase an earlier failure. Recovery failures always terminate the driver.
validation_rc=0
record_result() {
  case "$1" in
    0) ;;
    2) if ((validation_rc == 0)); then validation_rc=2; fi ;;
    *) validation_rc=1 ;;
  esac
  echo "validation stage rc=$1 overall=$validation_rc" >&2
}

guarded_probe() {
  local cards=$1
  shift
  sudo -n python3 -I -B "$ROOT/base/vendors/cambricon/validation.py" \
    --allow-candidate-runtime --cards "$cards" "$@"
}

# Require both the process code and a matching terminal summary. In
# particular, argument errors may return 2 with no partial result at all.
check_result() {
  python3 - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path

rc, path = int(sys.argv[1]), Path(sys.argv[2])
try:
    row = json.loads(path.read_text())
    print(path, {k: row.get(k) for k in ('status', 'measurement_status', 'monitoring_status')})
    if (row.get('report_error') or row.get('recovery_required') or
            (row.get('report_generation') or {}).get('status') == 'failed'):
        sys.exit(1)
    if (rc, row['status']) in ((0, 'passed'), (2, 'partial')):
        sys.exit(rc)
    stage, error = row.get('failure_stage'), row.get('error', '')
    if (rc == 1 and row['status'] == 'failed' and
            ((stage == 'lease' and 'already leased' in error) or
             (stage in ('host-preflight', 'locked-preflight') and
              ('is occupied' in error or 'open handles' in error)))):
        sys.exit(75)  # transient contention, only the retry driver retries
except (KeyError, TypeError, ValueError, OSError) as exc:
    print('Summary unreadable:', exc, file=sys.stderr)
sys.exit(1)
PY
}
