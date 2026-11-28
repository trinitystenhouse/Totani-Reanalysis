#!/usr/bin/env python3
"""Write robustness/<analysis>/README.md: fixed text per analysis (question, method, template set,
limitations, money plot) plus a headline table read from the report JSONs through the registry.
Rerun after new results:  python3 robustness/common/write_readmes.py"""
import sys, yaml, textwrap
from pathlib import Path
ROB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROB/"common"))
import collect_results as cr
reg = yaml.safe_load((ROB/"common/results_registry.yaml").read_text())

FG = ("**Foregrounds: 2D GALPROP.** The gas (pi0 decay plus bremsstrahlung, one template with the model's "
      "ratio fixed) and inverse-Compton templates are the GALPROP v54 sky maps of the Ackermann et al. (2012) "
      "interstellar-emission model in the baseline configuration of Totani (2025) (files `*_54_0e7e0006`, "
      "`Totani_paper_check/make_templates/build_gas_template.py`, `build_ics_template.py`). This is a 2D (R, z) "
      "azimuthally symmetric propagation model. The published fit (fig6) uses: `gas_psf`, `ics_psf`, `iso` "
      "(isotropic, free per bin), `ps` (4FGL point sources), `loopA_psf`, `loopB_psf` (Loop I shells), `fb_pos`, "
      "`fb_neg` (data-driven flat Fermi Bubbles, positive and negative parts, `build_bubbles_templates.py`) and "
      "the halo `nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf` (NFW rho^2, r_s = 21 kpc).")
COMMON_METHOD = ("Pixelwise Poisson likelihood sampled with emcee (64 walkers, up to 60,000 steps, early stop at "
                 "N/tau >= 50), one fit per energy bin, 13 log bins from 1.16 GeV to 1.06 TeV (k04-k06 = 10-40 GeV). "
                 "ROI |l| <= 60, 10 <= |b| <= 60, mask `mask_sources_combined_edep.fits` (the mask of the published "
                 "pixelwise fits) unless stated. The halo coefficient may go negative.")
LIMIT = "Statistical errors only, template-level, within the stated foreground model. 2 Delta lnL is a diagnostic, not a significance."
RUNIDS = "Run identifiers carry a historical `r2_` prefix. They name result folders on the cluster and in `$R2_CACHE`."

def table(tids):
    rows = []
    for t in tids:
        st = reg["tests"][t].get("state", "")
        for r in cr.headline_rows(reg, t):
            rows.append(f"| {t} ({st}) | {r['name']} | {r['value']} | `{r['source']}` |")
    if not rows:
        return "No headline numbers are registered for this analysis yet.\n"
    return "| test (state) | quantity | value | read from |\n|---|---|---|---|\n" + "\n".join(rows) + "\n"

def states(tids):
    return ", ".join(f"{t}: {reg['tests'][t].get('state','')}" for t in tids)

A = {}
A["latitude_bands"] = dict(title="Latitude bands", tests=["A1", "A2"], question=
 "Does the halo normalisation, relative to a rho^2 halo, change with Galactic latitude?",
 method="A2 fits each latitude band (|b| 10-20, 20-40, 40-60) on its own, with its own foreground coefficients. "
 "A1 fits the whole ROI once with the halo split into the three bands (`nfw_rho2split_b00_20_psf`, "
 "`_b20_40_psf`, `_b40_90_psf`), so the foregrounds are shared. A3 (the Asimov gate) fits a noise-free mock of the "
 "published model with the band templates and must return the input halo in each band.",
 templates="The published fig6 set with the halo replaced by the three band pieces (A1), or restricted to each band's ROI (A2).",
 limits=["A2 refits the foregrounds in every band, so it absorbs differently from a shared fit. Comparison with "
         "Cholis, Hu & Zhong (2026) in `cholis_bubbles` shows their larger factors come mostly from such per-region refitting.",
         "The 40-60 deg band has little statistical power (A3, NOTES sec. 7)."],
 money="(a) the halo spectrum averaged over each band, for A1 (shared fit, solid) and A2 (own fits, dashed), "
       "against the published halo over the whole ROI. (b) 2 Delta lnL of the three-band fit against the single halo, per bin.")
A["psi_shells"] = dict(title="Shells in angle from the Galactic Centre", tests=["A4"], question=
 "Is the excess spherically symmetric about the Galactic Centre? The halo is split into shells of angle psi.",
 method="One fit with the rho^2 halo split into psi 10-20 (the |b| >= 10 part), 20-30, 30-45 and > 45 deg "
 "(`nfw_rho2split_psi00_20_psf`, `_psi20_30_psf`, `_psi30_45_psf`, `_psi45_180_psf`). Gate: Asimov pulls of every shell.",
 templates="The published fig6 set with the halo replaced by the four shell pieces.",
 limits=["The shells average over longitude. The longitude structure is tested in `longitude_split` and `ics_longitude`."],
 money="(a) the halo spectrum averaged over each shell. Absolute intensity falls with angle in every comparison, "
       "consistent with emission centred on the Galactic Centre. (b) 2 Delta lnL of the shell fit against the single halo.")
A["longitude_split"] = dict(title="|b| x |l| split, north-south and loop-free", tests=["A5", "A5b"], question=
 "Where in latitude and longitude does the excess sit, and is it spherical? Is it north-south symmetric, and does it depend on the Loop I templates?",
 method="A5: the halo split into six pieces, |b| 10-20 and 20-60 times |l| 0-20, 20-40 and 40-60. A5b: (1) a "
 "sphericity test, in which a power law in psi fitted to the A4 shells predicts each A5 piece, (2) a north-south "
 "split (`bN`/`bS` x |l| 0-20 and 20-60), (3) the A5 fit without the Loop I templates.",
 templates="The published fig6 set with the halo replaced by the pieces. The loop-free fit drops `loopA_psf` and `loopB_psf`.",
 limits=["Each piece is anti-correlated with the ICS template, so the longitude structure could reflect the ICS "
         "template's shape. `ics_longitude` (A5c) tests this.",
         "Spiral arms in 3D foregrounds produce longitude structure that a 2D model cannot. `galprop_3d` tests this.",
         "A5 bin k12 and some A5b tasks are still to run (see the plot footer and the registry)."],
 money="(a) the halo spectrum in each A5 piece. (b) 2 Delta lnL of the A5 and A5b north-south splits against the single halo. "
       "(c) north against south.")
A["ics_longitude"] = dict(title="ICS template split in longitude", tests=["A5c"], question=
 "Is the longitude structure of the excess an artefact of the inverse-Compton template's longitude profile?",
 method="The A5 six-piece halo fit with the ICS template also split into three free |l| columns (0-20, 20-40, 40-180). "
 "Reading rule fixed before any fit (the scope note Sec. 5).",
 templates="The published fig6 set, the six A5 halo pieces, and the ICS template split into `ics_lsplit_l00_20`, `_l20_40`, `_l40_180`.",
 limits=["Within each |l| column the halo piece and the ICS column are anti-correlated at -0.8 to -0.93 (|b| < 20) "
         "and -0.6 to -0.8 (|b| > 20), so the split between them within a column is poorly determined. What survives is the pattern across columns."],
 money="(a) the halo spectrum in each piece with ICS free per column. (b) 2 Delta lnL against A5 (two extra ICS columns per bin) and against the single halo.")
A["ring_profile"] = dict(title="Ring profile and injected-electron replacements", tests=["A6", "A6b"], question=
 "Which emissivity profile describes the radial (ring) profile of the excess, and does an injected cosmic-ray electron population do better than a rho^2 halo?",
 method="Ring profiles in 5 deg rings of angle from the Galactic Centre for several versions of the excess: (a) the "
 "published no-halo residual, (c) the excess in the halo fit, (e) the A4 shells (primary). Candidate profiles: "
 "isotropic, NFW rho^1, rho^2, rho^2.5, injected electrons with diffusion-loss length 6 kpc and 3 kpc (bulge ISRF), and a "
 "CMB-only control. A6b adds pixelwise fits in which each injected template replaces the halo (`r2_ringfit_*`, 10-40 GeV).",
 templates="The published fig6 set. Injected-electron templates `hardic_bulge_burst_l_psf` (6 kpc), `hardic_bulge_burst_m_psf` "
 "(3 kpc) and `hardic_cmbonly_burst_m_psf` (CMB-only), built by `Totani_paper_check/make_templates/build_hardic_template.py`.",
 limits=["No candidate is a formally acceptable fit to the band ring profile. The excess is not spherical (`longitude_split`).",
         "Ring errors ignore PSF-correlated pixels. The deterministic own fits use `mask_sources_combined`, not the edep mask.",
         "Do not quote an all-bin rho^1 likelihood: `likelihood_all_bins` holds a broken bin (NOTES sec. 20).",
         "The CMB-only control is ruled out by its energy budget, not by the ring profile."],
 money="(a) the halo spectrum under test. (b) 2 Delta lnL against the no-halo fit for the rho^2 halo and for each injected "
       "template replacing it, pixelwise, 10-40 GeV. (c) the ring profile of the excess with the rho^2, 6 kpc and CMB-only "
       "models (amplitude and offset fitted to the primary version e).")
A["cholis_bubbles"] = dict(title="Cholis, Hu & Zhong (2026) bubble components", tests=["A7", "A8", "A8N", "A8F"], question=
 "Do the Flat Bubbles, Inner Bubbles and Cocoons of Cholis, Hu & Zhong (2026, arXiv:2610.10695) remove the halo when used in our fit?",
 method="A7 compares their region-by-region results with ours. A8 puts their three components into our pixelwise fit "
 "three ways: (i) added to our bubble templates, (ii) replacing our `fb_pos`/`fb_neg`, (iii) replacing them with the "
 "six-piece A5 halo. Each component has a free non-negative coefficient per bin. A8N is variant (ii) without the halo, "
 "for 2 Delta lnL. A8F is the published no-halo fit rerun on these pixels: it reproduced the published value at k04, "
 "which confirmed the published fig6 and fig4 fits already use these pixels, so it is not needed beyond that check.",
 templates="The published fig6 set, with their components `cholis_flatE_psf`, `cholis_inner_psf`, `cholis_cocoons_psf` "
 "converted from their Zenodo record 23199004 (CC BY 4.0) by `common/a8_cholis_templates.py`.",
 limits=["**Not their template set.** Their analysis used their own 2D GALPROP foreground models, which we do not "
         "reproduce. We use their bubble components inside our foreground model. In (ii) their components REPLACE our bubble "
         "templates, in (i) they are ADDED to ours.",
         "Their components were derived as residuals against their own foregrounds, so part of what they describe may be "
         "specific to that foreground model.",
         "The public maps are 0.25 deg Cartesian pixels without PSF smoothing, and all three share one spectral shape. Their "
         "fits used 0.1 deg pixels. The geometry matches their best-fit tables (Cocoons and Inner Bubbles parameters, edges E). "
         "Edges are therefore placed to about 0.125 deg here. Comparisons of fit quality between their bubbles and ours should "
         "say 'with the public templates'.",
         "Their maps carry almost no flux above about 370 GeV, so the top two bins do not test them."],
 money="(a) the halo spectrum with their components added (i) and replacing ours (ii), against the published halo. "
       "(iii) appears once its 10-40 GeV bins exist. (b) 2 Delta lnL of the halo against no halo on the same pixels: "
       "with our bubbles (published fig6 against fig4) and with theirs ((ii) against (ii) without the halo).")
A["point_sources"] = dict(title="Faint point-source injection", tests=["B"], question=
 "Could unresolved point sources below the catalogue threshold produce a halo-like signal?",
 method="Synthetic populations of faint sources are drawn from measured source-count distributions (Zechlin et al. "
 "2016b, Manconi et al. 2020, a millisecond-pulsar model after Calore et al. 2014, and Zechlin scaled by 10) and "
 "injected into noise-free mocks of the published model and into the data. The induced halo is measured with the "
 "published fit. A deterministic ensemble (`faint_runs/`) plus pixelwise checks on the cluster.",
 templates="The published fig6 set. The injected sources are added to the counts, not fitted as templates.",
 limits=["The report is blocked by its own validation checks (registry `requires`): the generator checks against the "
         "published source counts do not all pass. A recorded decision is needed before the report runs.",
         "Pixelwise checks cover k04-k06 only, by design."],
 money="(a) the halo on the data with and without an injected MSP population. (b) the halo induced on the mocks, as a "
       "percentage of the reference mock's halo, per bin and population.")
A["masking"] = dict(title="Mask stress and Bubble footprint masked", tests=["C", "BM"], question=
 "Does the halo depend on how point sources are masked (C), or on the Bubble region at all (BM)?",
 method="C refits the published model with six stricter source masks (flux and TS thresholds, radii up to 1 deg, all "
 "4FGL sources). BM removes the Bubble footprint entirely, either ours (the flat Bubbles, dilated by 0.5 deg) or the "
 "Cholis et al. edges E plus Cocoons, drops `fb_pos`/`fb_neg`, and fits with and without the halo (the scope note, written before any fit).",
 templates="The published fig6 set (without the bubble templates in BM).",
 limits=["Different masks use different pixels, so likelihoods are not compared across masks, only halo shifts.",
         "C has a recorded exception: the default-mask rerun is not within 1% of the published fit in every bin "
         "(`C_mask_stress.json : check_default_vs_fig6`, NOTES sec. 14).",
         "BM: in the Cholis-footprint variant the Asimov mock contains our bubble flux where it leaks outside their footprint, which the fit cannot model."],
 money="(a) the halo spectrum under each mask (C, solid) and with the Bubbles masked (BM, dashed, once run). (b) the "
       "halo shift against the default mask, per bin, in percent.")
A["galprop_3d"] = dict(title="3D GALPROP foregrounds", tests=["D", "DA8"], question=
 "Does the halo survive when the 2D foregrounds are replaced by 3D GALPROP v57 models (3D gas, spiral-arm cosmic-ray sources, and a 3D radiation field), with our own bubbles re-extracted against each model, and with the Cholis et al. bubble components in their place?",
 method="GALPROP v57 is run on the cluster for the models of Porter, Johannesson & Moskalenko (2017) and Johannesson, "
 "Porter & Moskalenko (2018): SA0, SA50 and SA100 (3D gas, `3Dgas_*_arms_final_nf`), each with the R12 and the F98 3D "
 "radiation field, plus the same models with the standard 2D radiation field as a control. Priority order: SA50 R12 "
 "(headline), SA50 F98, SA0 R12, then the rest (`da8_configs.TIERS`). Per model, `d3_pipeline.py` converts the sky maps "
 "to templates, re-extracts our Fermi-bubble templates with Totani's Stage-2 procedure, and compares them with his "
 "(Totani 2025 Sec. 3.1) as a ladder: our reproduction of his templates, the same 2D model through the grid converter, "
 "the same model rerun in v57, then each 3D model. Then two fits per model: our own (the fig6 setup with the model's "
 "gas, ICS and bubbles, with and without the halo, after an Asimov gate) and the Cholis et al. version (DA8: their "
 "three components in place of our bubbles, `da8_configs.py`, headline result, gate on SA50 R12).",
 templates="**Foregrounds: 3D GALPROP v57** for gas and ICS, one set per model (labels `gas_v57_<model>_psf`, "
 "`ics_v57_<model>_psf`). **Radiation field: 3D** (R12 or F98, Porter et al. 2017) for the six headline-grid models, "
 "the 2D standard ISRF for the four control models. **Bubbles:** our `fb_pos`/`fb_neg` re-extracted against each model "
 "(`fb_pos_v57_<model>`) for our own fit, the Cholis et al. Flat Bubbles (edges E), Inner Bubbles and Cocoons (their "
 "published templates, fixed) for DA8. Halo, isotropic, point sources and Loop I as fig6.",
 limits=["No 3D results exist yet (26 Oct 2026). The 3D-ISRF GALPROP runs start after the cluster storage upgrade.",
         "The 3D models differ from Totani's SL_Z6_R30_T150_C2 in cosmic-ray sources and propagation as well as in gas and radiation field, so the bubble ladder separates converter, code version and model, not 2D from 3D alone.",
         "DA8 keeps the Cholis et al. geometry fixed (derived on a 2D foreground). Re-deriving it on 3D foregrounds is out of scope.",
         "GALPROP code and data are not kept in this repo (licence). The run scripts are not distributed."],
 money="No money plot yet: no 3D-foreground fit has run. The bubble ladder figure is `figures/D3_bubbles_ladder.pdf` once the first model's bubbles exist.")
A["cascade_spectra"] = dict(title="Light-mediator cascade spectra", tests=[], question=
 "Can dark matter annihilating through a light mediator (one-step cascade) explain the halo spectrum better than prompt annihilation?",
 method="One-step cascade spectra (chi chi -> phi phi, phi -> SM, m_phi 0.6-2 GeV, several final states) and prompt b bbar "
 "and W+W- are fitted to the 13-bin halo spectrum of the published fit. For each: mass, cross section, dwarf-galaxy "
 "limits (McDaniel et al. 2024 SEDs), the boost required, and the CMB energy-injection bound. `wp4_cascade.py`.",
 templates="No template fit. The input is the published fig6 halo spectrum (2D GALPROP foregrounds).",
 limits=["Inverse-Compton emission from the cascade electrons and a full Sommerfeld calculation are not included. The resonant case is not excluded.",
         "The CMB bound uses a critical f_eff, still to be checked against Slatyer (2016) tables (NOTES sec. 22)."],
 money="(a) the halo spectrum the models are fitted to. (b) Delta chi^2 of each spectrum against prompt b bbar.")

for name, a in A.items():
    d = ROB/name
    scopes = sorted(p.name for p in d.glob("SCOPE*.md"))
    out = [f"# {a['title']}", "",
           f"**Question.** {a['question']}", "",
           "## Method", "", a["method"], "", COMMON_METHOD if name not in ("cascade_spectra",) else "", "",
           "## Template set", "", (FG if name != "galprop_3d" else "") , "", a["templates"], "",
           "## Limitations", "", "- " + LIMIT] + [f"- {x}" for x in a["limits"]] + ["",
           "## Status and headline numbers", "",
           (f"Registry state: {states(a['tests'])}. " if a["tests"] else "") +
           "Values below are read from the report JSONs by `common/collect_results.py` (p50 [p16, p84] where three numbers). "
           "Regenerate with `python3 robustness/common/collect_results.py summary`.", "",
           table(a["tests"]) if a["tests"] else "This analysis is not in the results registry: see `WP4_cascade.json` and NOTES sec. 22.\n",
           "## Reproduce", "",
           "```bash",
           "cd Totani_reanalysis",
           "python3 robustness/common/collect_results.py fetch" + (f"   # cached chains from the cluster" ),
           "python3 robustness/common/collect_results.py status" + (f" --tests {' '.join(a['tests'])}" if a["tests"] else ""),
           "python3 robustness/common/collect_results.py gates" + (f" --tests {' '.join(a['tests'])}" if a["tests"] else ""),
           "python3 robustness/common/collect_results.py report" + (f" --tests {' '.join(a['tests'])}" if a["tests"] else ""),
           f"python3 robustness/make_money_plots.py --analysis {name}" if name != "galprop_3d" else
           "# per model, in priority order (see d3_pipeline.py --help): templates, bubbles, register, configs, manifest\n"
           "python3 robustness/galprop_3d/d3_pipeline.py compare-bubbles   # bubbles against Totani (2025)\n"
           "python3 robustness/galprop_3d/da8_configs.py manifest --tier 1  # Cholis et al. version, headline tier",
           "```", "",
           ("`python3 robustness/cascade_spectra/wp4_cascade.py report` writes `WP4_cascade.json` (needs `hazma`).\n" if name == "cascade_spectra" else ""),
           "## Money plot", "",
           (f"`figures/{name}_money.pdf` (and `.png`). " if name != "galprop_3d" else "") + a["money"], "",
           "## Files", "",
           "- Scope (criteria fixed before running): " + ", ".join(f"`{s}`" for s in scopes),
           "- Lab notebook: `../the working notes (not distributed)`",
           f"- {RUNIDS}", ""]
    txt = "\n".join(x for x in out if x is not None)
    while "\n\n\n" in txt: txt = txt.replace("\n\n\n", "\n\n")
    (d/"README.md").write_text(txt)
    print("wrote", name)
