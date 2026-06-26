#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/test
OPENPI_DIR=${OPENPI_DIR:-${ROOT}/openpi}
ENV_PATH=${OPENPI_ENV:-${OPENPI_DIR}/.venv}

if [[ ! -x "${ENV_PATH}/bin/python" ]]; then
  echo "Missing openpi Python environment: ${ENV_PATH}" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "${ENV_PATH}/bin/activate"
cd "${ROOT}"

export PYTHONPATH="${OPENPI_DIR}/src:${PYTHONPATH:-}"
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-${ROOT}/openpi_cache}
export HF_HOME=${HF_HOME:-${ROOT}/.hf_cache}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${ROOT}/.hf_cache/datasets}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/matplotlib}
export XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}

mkdir -p "${HF_DATASETS_CACHE}" "${MPLCONFIGDIR}"

python "${ROOT}/piper_learning/48_openpi_jax_pi05_piper_sync_autonomous.py" "$@"
