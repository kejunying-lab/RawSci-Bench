#!/bin/zsh
exp1="${RAWSCI_EXPERIMENT:-${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/experiment/exp1}"; L=${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/workers/round_2026-12-03/run_logs
export RAWBENCH_WORK="${exp1%/*}" DISABLE_AUTOUPDATER=1 PATH="$exp1/runner-bin:$PATH"
cd $exp1/reviewer_probes_2026-11-30 && python3 identifier/identifier_probe.py run --execute --models gpt-6.2-sol gemini-4-neon claude-opus-5-5 --codex-home "${exp1%/*}/runner-home/codex" --run-name full --workers 2 >> $L/identifier.log 2>&1
