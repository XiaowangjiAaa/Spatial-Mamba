#!/usr/bin/env bash
set -Eeuo pipefail
PROJECT="${1:?Project path required}"
MODE="${2:-base}"
[[ "$MODE" =~ ^(base|openmmlab|check)$ ]] || { echo 'Invalid mode'; exit 1; }
[[ -f "$PROJECT/requirements.txt" && -d "$PROJECT/kernels/selective_scan" ]] || { echo 'Invalid project directory'; exit 1; }
mkdir -p "$PROJECT/setup-logs"
LOG="$PROJECT/setup-logs/setup-$(date +%Y%m%d-%H%M%S)-$$.log"
exec > >(tee -a "$LOG") 2>&1
trap 'rc=$?; echo "FAILED: line $LINENO (exit $rc). Log: $LOG"; exit "$rc"' ERR
echo "Project: $PROJECT | Mode: $MODE | Log: $LOG"
source /etc/os-release
[[ "$ID" == ubuntu && ( "$VERSION_ID" == 22.04 || "$VERSION_ID" == 24.04 ) ]] || { echo 'This installer supports Ubuntu 22.04/24.04 (native Linux or WSL2).'; exit 1; }
[[ "$(uname -m)" == x86_64 ]] || { echo 'Only x86_64 is supported'; exit 1; }
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export MAX_JOBS="${MAX_JOBS:-2}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11
FORGE="$HOME/.local/share/spatial-mamba/miniforge3"
ENV_DIR="$HOME/.local/share/spatial-mamba/env"
CACHE="$HOME/.cache/spatial-mamba"
export CUDA_HOME="$ENV_DIR"
export PATH="$ENV_DIR/bin:$PATH"
export LD_LIBRARY_PATH="$ENV_DIR/lib:$ENV_DIR/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PROJECT

detect_arch() {
    TORCH_CUDA_ARCH_LIST="$("$ENV_DIR/bin/python" -c 'import torch; assert torch.cuda.is_available(), "CUDA GPU unavailable"; major, minor = torch.cuda.get_device_capability(0); assert 7 <= major <= 9, "This CUDA 11.8 baseline supports Volta through Hopper; newer GPUs require another toolchain"; print(f"{major}.{minor}")')"
    export TORCH_CUDA_ARCH_LIST
    echo "Target CUDA architecture: $TORCH_CUDA_ARCH_LIST"
}
verify() {
    "$ENV_DIR/bin/python" -m pip check
    "$ENV_DIR/bin/python" "$PROJECT/verify_env.py"
}
finalize() {
    "$ENV_DIR/bin/python" -m pip freeze > "$PROJECT/setup-logs/installed-packages.txt"
    "$FORGE/bin/conda" list -p "$ENV_DIR" --explicit > "$PROJECT/setup-logs/conda-explicit.txt"
    ACTIVATE="$HOME/.local/share/spatial-mamba/activate.sh"
    {
        printf 'source %q\n' "$FORGE/etc/profile.d/conda.sh"
        printf 'conda activate %q\n' "$ENV_DIR"
        printf 'export CUDA_HOME=%q\n' "$ENV_DIR"
        printf 'export LD_LIBRARY_PATH=%q:%q${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\n' "$ENV_DIR/lib" "$ENV_DIR/targets/x86_64-linux/lib"
        printf 'export TORCH_CUDA_ARCH_LIST=%q\n' "$TORCH_CUDA_ARCH_LIST"
        printf 'export CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11 MAX_JOBS=2 OMP_NUM_THREADS=4 PYTHONNOUSERSITE=1\n'
        printf 'unset PYTHONPATH PYTHONHOME\n'
        printf 'cd %q\n' "$PROJECT"
    } > "$ACTIVATE"
    echo 'SUCCESS. In a Linux shell, activate the environment with:'
    printf 'source %q\n' "$ACTIVATE"
}
if [[ "$MODE" == check ]]; then
    [[ -x "$ENV_DIR/bin/python" ]] || { echo 'Environment missing. Run setup first.'; exit 1; }
    detect_arch
    verify
    finalize
    exit 0
fi

echo '[1/7] Checking GPU and installing system build tools (sudo password may be requested).'
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv
else
    /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.total --format=csv
fi
if [[ "$EUID" -eq 0 ]]; then
    SUDO=()
else
    command -v sudo >/dev/null || { echo 'sudo is required for installing build tools.'; exit 1; }
    SUDO=(sudo)
fi
"${SUDO[@]}" apt-get update
"${SUDO[@]}" apt-get install -y --no-install-recommends build-essential gcc-11 g++-11 curl ca-certificates git
mkdir -p "$CACHE" "$(dirname "$FORGE")"

echo '[2/7] Installing a private Linux Miniforge (Windows Conda is not changed).'
if [[ ! -x "$FORGE/bin/conda" ]]; then
    [[ ! -e "$FORGE" ]] || { echo "Incomplete installation exists at $FORGE; inspect it before retrying."; exit 1; }
    # The unversioned installer alias has no matching .sha256 asset.
    # Pin the actual release and its official SHA256 instead of guessing URLs.
    VERSION=26.9.4-2
    URL="https://github.com/conda-forge/miniforge/releases/download/$VERSION"
    FILE="Miniforge3-$VERSION-Linux-x86_64.sh"
    SHA256=bbaf16b3897da24c4be50315934ba74848f617b4495982841d6a0a60e0edbbdf
    # Reuse the installer downloaded by the earlier script if it is identical.
    if [[ ! -f "$CACHE/$FILE" && -f "$CACHE/Miniforge3-Linux-x86_64.sh" ]]; then
        if printf '%s  %s\n' "$SHA256" "$CACHE/Miniforge3-Linux-x86_64.sh" | sha256sum --check --status; then
            cp "$CACHE/Miniforge3-Linux-x86_64.sh" "$CACHE/$FILE"
        fi
    fi
    if ! printf '%s  %s\n' "$SHA256" "$CACHE/$FILE" | sha256sum --check --status 2>/dev/null; then
        curl --fail --location --retry 3 --connect-timeout 30 "$URL/$FILE" -o "$CACHE/$FILE.part"
        printf '%s  %s\n' "$SHA256" "$CACHE/$FILE.part" | sha256sum --check
        mv -f "$CACHE/$FILE.part" "$CACHE/$FILE"
    fi
    printf '%s  %s\n' "$SHA256" "$CACHE/$FILE" | sha256sum --check
    bash "$CACHE/$FILE" -b -p "$FORGE"
fi

echo '[3/7] Installing Python 3.10 and CUDA Toolkit 11.8 (several GB of downloads).'
CONDA_ARGS=(--yes --prefix "$ENV_DIR" --override-channels -c nvidia/label/cuda-11.8.0 -c conda-forge python=3.10 pip cuda-toolkit=11.8)
if [[ -x "$ENV_DIR/bin/python" ]]; then
    "$FORGE/bin/conda" install "${CONDA_ARGS[@]}"
else
    "$FORGE/bin/conda" create "${CONDA_ARGS[@]}"
fi
"$ENV_DIR/bin/nvcc" --version
"$ENV_DIR/bin/nvcc" --version | grep -q 'release 11.8'

echo '[4/7] Installing pinned PyTorch and project dependencies.'
CONSTRAINTS="$PROJECT/setup-constraints.txt"
python -m pip install -c "$CONSTRAINTS" pip setuptools wheel packaging ninja
python -m pip install -c "$CONSTRAINTS" torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -c "$CONSTRAINTS" -r "$PROJECT/requirements.txt" einops gdown==5.2.0
detect_arch

echo '[5/7] Building both CUDA extensions on the Linux filesystem.'
BUILD="$(mktemp -d "$CACHE/build-XXXXXXXX")"
cp -R "$PROJECT/kernels/selective_scan" "$BUILD/selective_scan"
cp -R "$PROJECT/kernels/dwconv2d" "$BUILD/dwconv2d"
# selective_scan hardcodes other architectures; add this GPU's architecture in
# the temporary build copy only. The original project source stays intact.
python - "$BUILD/selective_scan/setup.py" <<'PY'
import os, pathlib, sys
p = pathlib.Path(sys.argv[1])
s = p.read_text()
needle = '    cc_flag.append("arch=compute_80,code=sm_80")'
if needle not in s:
    raise RuntimeError('Unexpected selective_scan setup.py; review GPU flags manually.')
arch = os.environ['TORCH_CUDA_ARCH_LIST'].replace('.', '')
flag = f'arch=compute_{arch},code=sm_{arch}'
if flag not in s:
    addition = f'\n    cc_flag.extend(["-gencode", "{flag}"])'
    p.write_text(s.replace(needle, needle + addition, 1))
PY
python -m pip install -v -c "$CONSTRAINTS" --no-build-isolation --no-deps --force-reinstall "$BUILD/selective_scan"
python -m pip install -v -c "$CONSTRAINTS" --no-build-isolation --no-deps --force-reinstall "$BUILD/dwconv2d"
echo "Build files retained for diagnosis: $BUILD"

echo '[6/7] Optional detection/segmentation dependencies.'
if [[ "$MODE" == openmmlab ]]; then
    python -m pip install -c "$CONSTRAINTS" --only-binary=mmcv mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
    python -m pip install -c "$CONSTRAINTS" mmengine==0.10.1 mmdet==3.3.0 mmsegmentation==1.2.2 mmpretrain==1.2.0 ftfy regex
    python -c 'from mmcv.ops import nms; import mmdet, mmseg, mmpretrain; print("OpenMMLab imports OK")'
fi

echo '[7/7] Verifying GPU forward/backward and recording package versions.'
verify
finalize
