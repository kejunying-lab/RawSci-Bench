#!/bin/zsh
cd "${RAWSCI_EXPERIMENT:-${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/experiment/exp1}/open_weight"
~/.codex/skills/agent-api/scripts/agent-api run --provider tokenswitch --timeout 172800 -- python3 run_generation.py run --provider neolink --model kimi-k3.1-pro --scope full --budget-usd 80 --input-usd-per-million 2 --output-usd-per-million 10 --input-token-ceiling 60000 >> full_run_neolink.log 2>&1
