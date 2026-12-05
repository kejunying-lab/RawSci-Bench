#!/bin/zsh
cd "${RAWSCI_EXPERIMENT:-${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/experiment/exp1}/reviewer_probes_2026-11-30"
for m in gemini-4-neon gpt-6.2-sol; do for pass in 1 2 3; do python3 completion_probe.py run --execute --models $m --codex-home "~/Documents/Manual Library/Dendron/.cache/raw-data-bench-2026-11-22/rawbench-work/runner-home/codex" >> completion_rest.log 2>&1 && break; sleep 300; done; done
python3 completion_probe.py score >> completion_rest.log 2>&1
