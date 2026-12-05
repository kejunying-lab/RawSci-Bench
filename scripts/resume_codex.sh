#!/bin/zsh
# Resume the GPT runs after Codex rate limits: rerun the codex group, wait 30 min whenever it parks, up to 12 times,
# then recompute every number and figure of the manuscript (calls no model beyond the runs).
cd "${0:A:h}"
for i in {1..12}; do
  RUN_GROUPS=codex RAWBENCH_DIRECT_TIMEOUT=900 RUN_WORKERS=codex=3 python3 run_exp.py >> run_exp.out 2>&1
  tail -1 run_exp.log | grep -q 'parked={"codex"' || break
  echo "$(date +%H:%M:%S) codex parked again; resume loop waits 30 min (attempt $i)" >> run_exp.log
  sleep 1800
done
echo "$(date +%H:%M:%S) resume loop ended; running refresh" >> run_exp.log
zsh "${RAWSCI_CODE:-${0:A:h:h}}/analysis/refresh.sh" > refresh_after_codex.log 2>&1
echo "$(date +%H:%M:%S) refresh after codex runs exit $?" >> run_exp.log
