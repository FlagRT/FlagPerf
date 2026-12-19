# Source from a validation driver after setting ROOT. Never remove lock files.
recover_orphans() {
  sudo -n python3 -I -B "$ROOT/base/vendors/cambricon/recovery.py" --apply || {
    echo "FlagPerf recovery incomplete; inspect the recovery journal before retrying" >&2
    exit 1
  }
}
recover_orphans
trap 'recover_orphans' EXIT
