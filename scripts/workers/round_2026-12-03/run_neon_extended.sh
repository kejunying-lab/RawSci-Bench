#!/bin/zsh
P=${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}; Q=$P/workers/round_2026-12-03; L=$Q/run_logs
exp1="${RAWSCI_EXPERIMENT:-${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/experiment/exp1}"
export RAWBENCH_WORK="${exp1%/*}" RAWBENCH_DIRECT_TIMEOUT=21600 DISABLE_AUTOUPDATER=1 PATH="$exp1/runner-bin:$PATH"
cd $P; for b in $(cat $Q/w7/retained_text_list.txt); do python3 $Q/w7/extended.py run $b --model gemini-4-neon --workers 4 >> $L/extended_gemini-4-neon.log 2>&1; done
