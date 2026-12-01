# Knowledge That Knows What It Cannot See

**Observability-Aware Ontology Grounding of Imaging Phenotypes for Cross-Dataset Reasoning in Abdominal CT**

Project: **IPKG** (imaging-phenotype knowledge graphs) — the framework's application carries the same name.

Public companion repository for the manuscript (Computer Methods and Programs in Biomedicine, under review, 2026).
It contains the **result files, the scripts that produced them, the shipped phenotype corpora
and knowledge graphs, and the duplicate-scan audits**, organized so the main results can be
reproduced from this repository alone on CPU, and the compute-heavy stages from public data.

**Repository state for the submitted paper:** tag **`paper-submission`** (created at submission;
release candidates are tagged `IPKG-v1-rc*`). Every table cell in the paper names its source
file below and in [`TABLE_MAP.md`](TABLE_MAP.md).

## What the paper shows (headline numbers, all reproducible here)

| Result | Value | Source |
|:--|:--|:--|
| Primary retrieval benchmark, predicted phenotypes + γ (Table 3, config ii), corrected relevance labels | mAP **0.967** (113-case pool); organ-conditioned baselines 0.880–0.930; random-order floor 0.880; Holm p = 6.5×10⁻⁴ for every F1 contrast | `results/retrieval/dedup/final_rows_2026-10-08.json` (inputs: `baselines_corrected_labels_2026-10-05.json`) |
| Large-pool stress test on the de-duplicated **1,311**-case pool (Table 4) | (ii) mAP **1.000** full pool and on the 638-case CT sub-pool (113 + 525 FLARE23 candidates with a CT); external baselines 0.237–0.476 on the sub-pool, Holm p = 6.5×10⁻⁴ | full pool `results/retrieval/dedup/retrieval_tables_1311_2026-10-07.json`; sub-pool `final_rows_2026-10-08.json`, `ct_subpool_1311_2026-10-06.json` |
| Duplicate-scan censuses (Appendix B): **114 twins removed** from the cross-dataset pool (78 + 13 by the axis-normalized census + 11 by the CT-voxel second pass + 14 by the grid-census third pass, less two records removed in error and restored (FLARE23_0042, FLARE23_0102); complete census `flare23_twin_census_complete_2026-10-03.json` — all annotation-independent, mask-overlap- or exact-tumor-voxel-confirmed); FLARE23 re-shares **116/131** LiTS volumes; residual: **673** pool FLARE23 records (no CT in any release copy) are label- AND grid-screened — none shares a voxel grid with any query (census JSON `second_pass`/`third_pass` sections; elimination gate 4/4 PASS: `twin_elimination_gate_2026-09-24.json`; disclosed caveat: a resampled re-share evades the grid and CT-voxel tests equally) | pool 1,425 → **1,311** | `results/audit/` (eight audit files) |
| Statement-level report consistency (Table E.3) | **0.946** (573 of 606 statements; containment, closed rule, 0.872) | `results/summarization/statement_precision_table_e3.json` |
| LLM relevance-judge study (Table 5) | κ 0.669, judge-relevance mAP 0.983 | `results/llm_expert/llm_expert_study_qwen3_32b.json` |
| Q10 joint single-pass timing (Appendix F) | 21.3 s per case on 36 KiTS23 volumes, IQR 15.0–35.8 | `results/queries/q10_joint_timing_kits.json` |

### CMPB revision additions (branch `cmpb`, Supplementary Appendix P; nothing above recomputed)

| Paper item | Headline | Source file |
|:--|:--|:--|
| Cross-organ verdicts on composite records (Table P.1) | Q5 T rate 0.972 / 0.946 / 0.920 on liver × kidney / liver × pancreas / kidney × pancreas (3,948 two-lesion composites; the rest are U, each containing a predicted-side miss, under the Q5 rule fixed 2026-12-01); Q4a / Q4b specificity 1.000 on 175,037 one-lesion composites, Q5 U on all of them | `results/queries/composites_cross_organ_2026-11-30.json` |
| Scan-identity retrieval (Table P.2; a limitation: the ranker matches phenotype classes, not scans) | twin MRR 0.014 on the pre-de-duplication pool, 0.048 within FLARE23; 49 of 112 twins in the top tie group, 63 not (45 of the 54 burden disagreements are collection-specific burden cut-points); the FLARE23 pool records carry no containment or sub-site | `results/retrieval/scan_identity/scan_identity_2026-11-28.json` |
| Finding-weighted score (Table P.3; sensitivity analysis) | baseline = the published corrected arm, reproduced cell for cell; under finding-weighting the stress-test (iii) 0.916 → 1.000 and (iii′) 0.749 → 1.000, stratum (c) 0.660 → 1.000, primary (ii) unchanged | `results/retrieval/finding_weighted/finding_weighted_2026-11-28.json` |
| Composites as retrieval candidates (Table P.4, provisional) | the false-penalty term of the coverage-blind scores, exercised with the Set A composites in the 1,311 pool: ΔmAP vs (ii) under the current score (iii) −0.009, (iii′) −0.526; under finding-weighting (iii) −0.048, (iii′) −0.048 (Holm 10⁻⁴), so ignoring observability still costs once a candidate carries a finding the query cannot see | `results/retrieval/composites_candidates/composites_candidates_2026-11-28.json` |
| Text-prompted slice-gated arm (Table P.5, provisional; revision item 5) | masks without a box on the 113 cases (organ Dice 0.878, tumor 0.685 over the 113 cases; 0.937 / 0.822 on KiTS23); same 4 predicted misses; multiplicity agreement 67/113 vs 101/113 semi-oracle, so Q7b precision 0.333 vs 0.938; primary benchmark (ii) 0.933 vs 0.967 (−0.034 [−0.048, −0.022]); the observability ladder holds ((iii) −0.033, (iii′) −0.061, (iv) −0.480 vs (ii), Holm 2×10⁻⁴) | `results/kg/slice_gated_arm_113_2026-11-29.json` |
| Containment in the frozen corpora (a limitation) | "boundary" on all 113 reference lesions and all 260 FLARE23 reasoning-suite lesions (raw-overlap rule on mutually exclusive labels; the closed rule of Equation 1 gives 55/113 and 105/260 contained in the `containment_v2/` side corpora, which no frozen retrieval or reasoning table uses) | `results/kg/containment_distribution_2026-11-30.json` |
| Underived containment as a void axis (Table P.6, provisional; a sensitivity arm) | dropping the never-derived containment of the FLARE23 pool records from the organ mean moves the stress test (iii) 0.916 → 0.921 and (iii′) 0.749 → 0.750, stratum (c) 0.660 → 0.871, scan-identity MRR 0.014 → 0.024 on the full pool; Table 3 and the (iv) rows do not move; the evaluated score stays as published | `results/retrieval/containment_void/containment_void_2026-11-30.json` |


## Layout

```
corpora/        per-patient phenotype records (GT + predicted, all datasets), the de-duplicated
                FLARE23 pool (1,196 records; the 1,311-pool version with 1,198 records is
                corpora/reissue_2026-10-03/), sub-site-corrected re-issues in corpora/reissue_2026-10-01/, and containment_v2/ side corpora (see its README)
kg_graphs/      built knowledge graphs (imaging_kg_*.ttl, unified_mmkg_*.json), schema,
                ontology mappings (SNOMED CT / NCIt), organ-volume atlas
queries/        the 10 SPARQL query families (.rq), the query-suite evaluators, runners
results/        every result JSON behind the paper's tables, by pipeline stage; the three
                duplicate-scan audit files are under results/audit/
scripts/        the producing scripts, mirrored by stage (segmentation / kg / retrieval /
                summarization / repair / llm_expert / audit / study / reports)
ipkg-v2/        application-side audit instruments: clinical-correctness validator (slice-gate and
                box test), rendered-page walk, convention-A scorer, 1,311-pool table builder, split
                pack, cut-over record (see ipkg-v2/README.md)
```

## Quick start (CPU, ~10 minutes)

```bash
pip install -r requirements.txt          # core: numpy scipy scikit-image scikit-learn nibabel rdflib
# 1,309-vintage cross-check of the retrieval graph rows (Tables 3, 4, G.1) on the shipped corpora:
export VKG_FLARE_CORPUS=$PWD/corpora/corpus_flare23_kg_dedup.json VKG_RES_DIR=/tmp/vkg_repro
python scripts/retrieval/retrieval_tables_789.py
python scripts/retrieval/retrieval_iii_prime.py
# Reproduce the query-suite verdicts (Table 2):
python queries/query_suite_eval.py
```
Expected (published labels, 1,309-vintage cross-check; the manuscript's values are the 1,311-case run in `results/retrieval/dedup/final_rows_2026-10-08.json`): Table 3 (ii) mAP 0.972 · Table 4 (ii) 0.999 full pool / 0.997 sub-pool, (iii) −0.061, (iv) −0.666 · (iii′) −0.264
[−0.279, −0.239] — byte-comparable to `results/retrieval/dedup/`. The corrected-label rows are re-scored by
`scripts/retrieval/baselines_corrected_labels.py` and `baselines_subpool_1311.py` (they need the baseline feature cache;
see `REPRODUCING.md`); both refuse to write unless their reproduction gates pass. Full instructions, including
the GPU stages and the audits: [`REPRODUCING.md`](REPRODUCING.md).

## Data availability

All imaging data are public releases: **FLARE23** (MICCAI FLARE 2023), **LiTS** (via MSD
Task03_Liver, which carries the original NIfTI headers), **KiTS23**, **MSD Pancreas**. This
repository ships derived per-patient phenotype records and graphs only — no image data, no PHI
(all sources are de-identified public challenge sets). The 576 semi-oracle predicted FLARE23
masks behind Table E.2 (the intermediate segmentation outputs the KG records are extracted from)
are available from the project data share
<https://drive.google.com/open?id=1uxsSQpWIWbxSDAiDrLJMHpJ4N5uOq4HQ>
(576 masks as `masks_predicted_flare23.zip`, `MANIFEST.md5` checksums, `burden_tercile_cutpoints.json`,
the FLARE23_0405 case-study mask, and the FLARE23 citation/licence notes, CC BY-NC-SA 4.0) — cite this
link plus the repository tag `cmpb-submission` (the submitted state; `paper-submission` is the JBI state) in the Data Availability statement.

## Clinician relevance study (Section 2.6; Supplementary Appendices H, M.14 and N.6)

The study design is prespecified in the manuscript (Section 2.6 and Supplementary Appendix H). The instantiated 30-query packet,
grading sheets, and interim judge labels are **withheld from this public snapshot until grading
completes**, to avoid contaminating the blinded raters; they will be added in a post-study
release together with the graded results and the design document.

## Determinism notes

Retrieval/statistics are seeded (query bootstrap B=5,000, sign-flip permutation B=20,000): seed
20261003 for the final Table 3 and Table 4 CT sub-pool contrasts (`baselines_corrected_labels.py`,
`baselines_subpool_1311.py`), seed 20260920 for the 1,309-vintage stratum (c) cross-check CIs (`tab9c_metric_cis.py`),
and seed 12345 elsewhere (other retrieval and closed-loop statistics, F5 analysis, study-set
instantiation). Two historical nondeterminism sources were
found and fixed and are documented in the scripts: a `PYTHONHASHSEED`-dependent tie-break in
the host-rule check, and a corpus-glob hazard (see `corpora/containment_v2/README.md`).

## License and citation

License: to be finalized by the authors before the repository is made public.
Cite as: *Knowledge That Knows What It Cannot See: Observability-Aware Ontology Grounding of Imaging Phenotypes for Cross-Dataset Reasoning in Abdominal CT.* Computer Methods and Programs in Biomedicine, under review, 2026. (Full citation added upon acceptance.)
