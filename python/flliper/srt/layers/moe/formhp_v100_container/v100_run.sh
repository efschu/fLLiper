#!/bin/bash
# v100_run.sh <arguments of python> -- runs this tree's Python on the V100 cards: the interpreter of their ranks, in the driver namespace of their ranks (nvv_c.sh). For tools that need the card
# itself and no server, such as the form file of the V100 experts:
#
#   v100_run.sh -m flliper.srt.layers.moe.formhp_formstore_build <checkpoint> --form 1cat
#
# As for a rank (entrypoints/foreign_rank.child_env) the environment is built from nothing but the FLLIPER_* and NVV_C_* words: the image's own library paths belong to the other driver.
set -eu
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
WORDS=()
while IFS= read -r -d '' w; do case $w in FLLIPER_* | NVV_C_*) WORDS+=("$w") ;; esac; done < <(env -0)
exec env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 "PYTHONPATH=$(cd "$HERE/../../../../.." && pwd)" ${WORDS[@]+"${WORDS[@]}"} \
  "$HERE/nvv_c.sh" "${FLLIPER_V100_SCHED_PYTHON:-${FLLIPER_V100_HOME:-/opt/flliper/v100}/bin/python}" "$@"
