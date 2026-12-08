#!/usr/bin/env bash
# Native Linux entry point; also works in WSL2. No Windows tools are required.
set -Eeuo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODE=openmmlab
case "${1:-}" in
    ''|--with-openmmlab) ;;
    --base) MODE=base ;;
    --check) MODE=check ;;
    -h|--help)
        echo 'Usage: bash setup_linux.sh [--with-openmmlab|--base|--check]'
        echo 'Ubuntu 22.04/24.04 x86_64 with a working NVIDIA driver.'
        echo 'Default: install Python 3.10, CUDA 11.8, PyTorch and segmentation dependencies.'
        echo 'The installer also works as root in Ubuntu GPU containers.'
        echo 'MAX_JOBS=2 by default; override it to control compilation memory use.'
        exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo 'Pass only one installation mode.' >&2; exit 2; }
exec bash "$PROJECT/setup_env_wsl.sh" "$PROJECT" "$MODE"
