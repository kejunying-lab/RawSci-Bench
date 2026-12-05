#!/bin/zsh
cd "${RAWSCI_EXPERIMENT:-${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/experiment/exp1}/reviewer_probes_2026-11-30"
python3 completion_probe.py run --execute --models gpt-6.2-sol gemini-4-neon --codex-home "~/Documents/Manual Library/Dendron/.cache/raw-data-bench-2026-11-22/rawbench-work/runner-home/codex" >> completion_full_run.log 2>&1
python3 completion_probe.py run --execute --models claude-fable-5-2 claude-opus-5-5 --codex-home "~/Documents/Manual Library/Dendron/.cache/raw-data-bench-2026-11-22/rawbench-work/runner-home/codex" >> completion_full_run.log 2>&1
python3 completion_probe.py score >> completion_full_run.log 2>&1
