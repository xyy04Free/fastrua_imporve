#!/usr/bin/env bash
# Install into project-owned environments. Do not activate or modify system Python.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$root"
rua=$root/.vendor/Fast-RUA
revision=51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd
sam_revision=8a0d491a3db545df8ef4a72893a01dbb5de8a33d
target=${1:-all}
py=${BASE_PY:-python3.11}
die() { echo "setup_gpu: $*" >&2; exit 1; }

case "$target" in
    all|client|sim|sam3|server) ;;
    *) die "usage: bash scripts/setup_gpu.sh [all|client|sim|sam3|server]" ;;
esac
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || die "Linux x86_64 required"
[[ ! "$root" =~ [[:space:]] ]] || die "LIBERO's env.sh needs a workspace path without spaces"
unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_PREFIX PIP_USER VIRTUAL_ENV
if [[ "$target" != server ]]; then
    "$py" -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'
fi

# No checkpoints, RL environment, or 27B model in this installation.
if [[ ! -e "$rua" ]]; then
    mkdir -p "$root/.vendor"
    git init -q "$rua"
    git -C "$rua" remote add origin https://github.com/roboterax/Fast-RUA.git
    git -C "$rua" sparse-checkout set --cone harness serving scripts src examples/eval
fi
[[ -d "$rua/.git" ]] || die "unexpected upstream directory $rua"
if ! git -C "$rua" rev-parse --verify --quiet HEAD >/dev/null; then
    [[ $(git -C "$rua" remote get-url origin) == https://github.com/roboterax/Fast-RUA.git ]] ||
        die "unexpected upstream remote"
    git -C "$rua" fetch --depth=1 --filter=blob:none origin "$revision"
    git -C "$rua" checkout --detach "$revision"
fi
[[ $(git -C "$rua" rev-parse HEAD) == "$revision" ]] ||
    die "$rua already exists at another revision; move it aside or use a fresh project directory"
git -C "$rua" diff --quiet HEAD -- || die "tracked upstream files have local changes"

venv() {
    if [[ ! -e "$1" ]]; then
        "$py" -m venv "$1"
        touch "$1/.fastrua-managed"
    fi
    [[ -f "$1/.fastrua-managed" ]] || die "refusing to modify existing environment $1"
    "$1/bin/python" -m pip install --upgrade pip
}

if [[ "$target" == all || "$target" == client ]]; then
    venv .venv
    .venv/bin/python -m pip install -r "$rua/harness/requirements.txt" 'huggingface_hub>=1,<2'
    PYTHONPATH="$rua/harness/src" .venv/bin/python -c 'import rua_harness.benches.run'
fi

if [[ "$target" == all || "$target" == sim ]]; then
    # Scope every mutable path to this checkout, including upstream's extracted sources.
    (
        unset SETUP_DIR VENV DATA_DIR SRC_TARBALL_DIR SRC_DIR ASSETS_DIR CONFIG_DIR LOG_DIR
        BASE_PY="$py" bash "$rua/harness/scripts/setup/setup_libero.sh"
    )
fi

if [[ "$target" == all || "$target" == sam3 ]]; then
    venv .venv-sam3
    sam=.venv-sam3/bin/python
    "$sam" -m pip install --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.7.0 torchvision==0.22.0
    # SAM3 imports pkg_resources and several optional video dependencies at module load.
    "$sam" -m pip install 'setuptools<82' numpy==1.26.4 opencv-python-headless==4.11.0.86 \
        einops psutil decord pycocotools scipy \
        "sam3 @ git+https://github.com/facebookresearch/sam3.git@$sam_revision"
    "$sam" -c 'from sam3.model_builder import build_sam3_image_model; from sam3.model.sam3_image_processor import Sam3Processor'
fi

if [[ "$target" == all || "$target" == server ]]; then
    WORK_DIR="$root/.vendor/serving" bash "$rua/scripts/install.sh" server
fi
echo "Installed: $target. For model downloads see docs/GPU.md."
