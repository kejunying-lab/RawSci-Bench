#!/bin/zsh
# Gemini 3.8 Flash is retired: end its run_list loop (which sleeps 30 min between 12 passes) when lane 1 reaches it, so lane 1 moves on.
until pgrep -f "run_list.sh gemini-3.8-flash" >/dev/null; do sleep 120; done
pkill -f "run_list.sh gemini-3.8-flash"; echo "$(date '+%m-%d %H:%M:%S') skipped retired gemini-3.8-flash" >> ${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/workers/round_2026-12-03/run_logs/round.log
