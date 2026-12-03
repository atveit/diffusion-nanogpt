#!/usr/bin/env bash
set -euo pipefail

NPROC="${NPROC:-8}"

if [[ $# -eq 0 ]]; then
    exec torchrun --standalone --nproc_per_node="${NPROC}" train_diffusion.py --track block --steps 1800
fi

if [[ "$1" == --* ]]; then
    exec torchrun --standalone --nproc_per_node="${NPROC}" train_diffusion.py "$@"
fi

TRACK="$1"
shift

case "${TRACK}" in
    block_sprint|1a)
        exec torchrun --standalone --nproc_per_node="${NPROC}" train_diffusion.py --track block --steps 1800 "$@"
        ;;
    block_full|1b)
        exec torchrun --standalone --nproc_per_node="${NPROC}" train_diffusion.py --track block --steps 4500 "$@"
        ;;
    block)
        exec torchrun --standalone --nproc_per_node="${NPROC}" train_diffusion.py --track block "$@"
        ;;
    mdlm|2)
        exec torchrun --standalone --nproc_per_node="${NPROC}" train_diffusion.py --track mdlm "$@"
        ;;
    data_constrained|3)
        exec torchrun --standalone --nproc_per_node="${NPROC}" train_diffusion.py --track data_constrained --max-train-seconds 300 "$@"
        ;;
    *)
        echo "Unknown track '${TRACK}'. Use: block_sprint | block_full | mdlm | data_constrained" >&2
        exit 1
        ;;
esac
