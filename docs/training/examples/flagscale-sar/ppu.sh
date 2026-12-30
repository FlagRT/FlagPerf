# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
card=${PPU_CARD:?Specify the allocated idle card index}
[[ $card =~ ^[0-9]+$ ]]
ppu-smi | awk -v n="$card" '/MiB.*MiB/{if(i++==n && $9=="2MiB" && $13=="0%") ok=1} END{if (!ok) {print "Check card allocation, usage and ppu-smi format"; exit 1}}'
image=1ba7ead15378160ba9aa1dafcfb77686de6b16732590ffab062bab19c60c32b8
exec docker run --rm --network none --shm-size=16g -e HOME=/w -w /w -v "$PWD:/w" -v "$here:/replay:ro" \
  --device=/dev/alixpu_ctl --device=/dev/alixpu --device="/dev/alixpu_ppu$card" "$image" bash /replay/run.sh thead
