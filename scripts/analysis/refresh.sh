#!/bin/zsh
# Regenerate manuscript data and tables from stored runs. Figures are built separately.
set -eu
export PYTHONDONTWRITEBYTECODE=1
export PATH="/opt/homebrew/bin:$PATH"
unset RAWBENCH_STRICT_STRUCTURED RAWBENCH_REJECTED LENIENT
if [[ ${1:-} == --tables-only ]]; then
  shift
  exec python3 -B "${0:A:h:h}/release/tables_only.py" "$@"
fi
cd "${0:A:h:h}"
MS=$PWD
EXP=$(python3 -c 'import sys; sys.path.insert(0, "analysis"); from paper_suite import EXPERIMENT; print(EXPERIMENT)')
REPLAY="${EXP:h}"
export TMPDIR="$REPLAY/tmp"
mkdir -p "$TMPDIR" "$REPLAY/matplotlib"
export MPLCONFIGDIR="$REPLAY/matplotlib"
if [[ ${1:-} != --resume-costs && ${1:-} != --resume-supplements ]]; then
python3 analysis/specialist_adjudication.py
python3 analysis/replay_paper.py stage
python3 analysis/replay_paper.py round
cd "$EXP"
python3 analyze.py > analyze.txt
python3 compare_pairs.py > pairs.txt
LENIENT=1 python3 compare_pairs.py > pairs_lenient.txt
python3 prospective.py > prospective.txt
python3 post_contacts.py > post_contacts.txt
python3 continuation.py > continuation.txt
python3 controls.py > controls.txt
python3 memprobe.py score > probes/score.txt
cd "$MS"
python3 analysis/build_tables.py > analysis/build_tables.txt
python3 analysis/metrics_by_domain_2026-12-03/build.py
python3 analysis/protocol_table_2026-12-03/build.py
python3 "$EXP/audit_supplements.py" > "$EXP/audit_supplements.txt"
fi
if [[ ${1:-} != --resume-supplements ]]; then
python3 analysis/round_served_usage.py
python3 analysis/model_costs.py --paper-only
python3 analysis/opus5_reference_cost.py
fi
python3 analysis/fallback_units.py
python3 analysis/round_supplements.py
python3 analysis/paper_numbers.py
python3 workers/nature-2026-11-27/tables/output/build_tables_nature.py
