P=${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}; Q=$P/workers/round_2026-12-03; L=$Q/run_logs
exp1="${RAWSCI_EXPERIMENT:-${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/experiment/exp1}"; R=$exp1/reviewer_probes_2026-11-30; H="${exp1%/*}/runner-home/codex"
export RAWBENCH_WORK="${exp1%/*}" RAWBENCH_DIRECT_TIMEOUT=21600 DISABLE_AUTOUPDATER=1 PATH="$exp1/runner-bin:$PATH"
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $L/round.log; }
state() { python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('state'))" "$1" 2>/dev/null || echo none; }
B=(w3-bh-hte-ood w6-trialbench chemllmbench-iupac w8-bprna-new w8-bprna-ts0-macro w6-completerxn w8-ogbg-molhiv g3-w2-hint-phase-i ecg200 w6-bend)
