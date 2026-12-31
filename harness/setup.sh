#!/usr/bin/env bash
# Install the pinned PyRUA-Lean harness and its SAM3 and RoboTwin environments.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

usage() {
    echo "Usage: ./harness/setup.sh [--gpu INDEX|none]"
    echo "Choose the GPU for the SAM3 installation check. Default: SAM3_CHECK_GPU or none (skip)."
}
case ${1:-} in
    -h|--help) usage; exit 0 ;;
    --gpu) [[ $# == 2 ]] || { usage >&2; exit 2; }; export SAM3_CHECK_GPU="$2" ;;
    "") export SAM3_CHECK_GPU="${SAM3_CHECK_GPU:-none}" ;;
    *) usage >&2; exit 2 ;;
esac
[[ $SAM3_CHECK_GPU =~ ^([0-9]+|none)$ ]] || { usage >&2; exit 2; }
for tool in bwrap /usr/bin/python3 git conda "${PYTHON:-python3.11}"; do
    command -v "$tool" >/dev/null || { echo "Missing dependency: $tool" >&2; exit 1; }
done

# Check namespace support before downloading simulator assets.
if ! bwrap --unshare-all --unshare-user --disable-userns --die-with-parent \
    --ro-bind /usr /usr --ro-bind-try /lib /lib --ro-bind-try /lib64 /lib64 \
    --size 67108864 --tmpfs /tmp -- /usr/bin/true; then
    echo "Use a Linux host with Bubblewrap 0.8+ and unprivileged user namespaces." >&2
    exit 1
fi

COMMIT=fbabc0e341b0aad39cde12dd5c49e34a112846b3
if [[ ! -d PyRUA-Lean/.git ]]; then
    git init -q PyRUA-Lean
    git -C PyRUA-Lean remote add origin https://github.com/DAGroup-PKU/PyRUA-Lean.git
fi
git -C PyRUA-Lean fetch -q --depth 1 origin $COMMIT
git -C PyRUA-Lean checkout -q $COMMIT

# Keep the worker separate from the simulator and model credentials.
worker="$PWD/env/worker/bin/python"
/usr/bin/python3 -m venv --symlinks --without-pip "$PWD/env/worker"
"${PYTHON:-python3.11}" -m pip --python "$worker" install --only-binary=:all: numpy==2.2.6 pillow==11.3.0 scipy==1.15.3
PYTHONPATH="$PWD/PyRUA-Lean/src" "$worker" -B - <<'PYTHON'
import sys
from pathlib import Path
from worker import Worker

with Worker(sys.executable, Path("env/worker-check.log")):
    print("Isolated Python worker ready.")
PYTHON

bash PyRUA-Lean/install/sam3.sh "$PWD/env/sam3"
bash PyRUA-Lean/install/robotwin.sh "$PWD/env"
echo "Installation complete. See harness/README.md for the SAM3 and RoboTwin commands."
