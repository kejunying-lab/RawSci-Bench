#!/bin/zsh
# Effort runs and completion probes (resumable), run inside tmux session rawsci.
cd "${RAWSCI_EXPERIMENT:-${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/experiment/exp1}/reviewer_probes_2026-11-30"
python3 effort_runs.py --run --execute --workers 3 >> effort_full_run.log 2>&1; python3 effort_runs.py --score >> effort_full_run.log 2>&1
