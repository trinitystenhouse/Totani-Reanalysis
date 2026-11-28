#!/usr/bin/env bash
# Build + fit the bulge-ISRF hard-IC templates (2026-09-04, in response to a question on Sec. III F 3). Deterministic per-bin global fits only
# (minutes each), NOT the pixelwise MCMC. Run from the repository
# repo root with the fermi conda env active:
#
#   bash Totani_reanalysis/mcmc/run_hardic_bulge.sh            # build + fit + report
#   bash Totani_reanalysis/mcmc/run_hardic_bulge.sh --no-build # templates already built
#
# Outputs:
#   fermi_data/totani/processed/templates/mu_hardic_bulge_burst_{m,l}_psf_counts.fits
#   Totani_reanalysis/mcmc/global_systematics/hardic_bulge_burst_{m,l}/   (halo retained)
#   Totani_reanalysis/mcmc/hardic_only/bulge_burst_{m,l}/                 (halo removed)
#   Totani_reanalysis/systematics/hardic_bulge_report.md
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
BFIELD=3.0
TAGS=(burst_m burst_l)

if [[ "${1:-}" != "--no-build" ]]; then
  for t in "${TAGS[@]}"; do
    python Totani_paper_check/make_templates/build_hardic_template.py \
      --variant "bulge_${t}" --b-field-ug "$BFIELD"
  done
fi

cd Totani_reanalysis/mcmc
for t in "${TAGS[@]}"; do
  python run_global_from_config.py --config "configs/systematics/hardic_bulge_${t}.json"
  python run_global_from_config.py --config "configs/hardic/hardic_only_bulge_${t}.json"
done

cd ..
python systematics/hardic_report.py \
  --tags burst_m burst_l bulge_burst_m bulge_burst_l \
  --outfile systematics/hardic_bulge_report.md
echo "Report: Totani_reanalysis/systematics/hardic_bulge_report.md"
