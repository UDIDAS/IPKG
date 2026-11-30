#!/usr/bin/env python3
"""The text-prompted, slice-gated mask setting carried through the pipeline (CMPB revision, study lead's item 5).

Masks: scripts/segmentation/regen_predicted_masks_113.py --prompt text --tag slice_gated (class text only, no box,
the reference used solely for slice selection; checkpoints sam3_organ_generic_kg.pth and sam3_tumor_generic.pth, the
all-four tumor stage, both hash-verified against the manifest).  Per-case Dice and voxel counts in the sidecars;
has_tumor concordance with the frozen semi-oracle records in results/segmentation/regen_masks_113_slice_gated_fidelity.json.

1. Records.  Built from the slice-gated masks with the frozen corpus rules (scripts/kg/build_predicted_corpus.py):
   organ / tumor voxel counts from the independent masks (sidecar), has_tumor = any tumor voxel, multiplicity =
   ndimage.label components >= 2, containment = "contained" if >= 90% of the tumor lies inside the organ mask else
   "boundary", burden = within-collection tertiles of the predicted tumor voxel count (the frozen tertile code),
   volumes in cm3 from the NIfTI voxel volume (LiTS: the 256^2 slab grid, voxel volume x 4 as the frozen corpus),
   pancreatic sub-site by the corrected patient-coordinate rule (scripts/kg/pancreas_subsite.py) on gland = organ |
   tumor; "na" elsewhere.  -> corpora/slice_gated_2026-11-29/corpus_predicted_{kits,lits,msd}_slice_gated.json
2. Graph fidelity vs the reference records (corpus_gt_* volumes; P reference records for the categorical axes):
   organ-volume r / MAPE, tumor-volume r / MAPE (cases with a tumor on both sides), has_tumor concordance, per-axis
   agreement (burden, multiplicity, containment, sub-site on the pancreas), all four axes agreeing; the semi-oracle
   arm (the records behind Tables 2-3, corrected arm) is scored the same way beside it.
3. Query suite (queries/query_suite_eval.score, the Table 2 families) on the slice-gated records vs the reference.
4. Primary retrieval benchmark: the Table 3 block ((i)-(iv), corrected arm scorer = void fix, relevance = the
   published corrected labels) with the slice-gated records ranking; comparators vs (ii) with Holm within the block;
   and slice-gated (ii) vs semi-oracle (ii), paired on the 113 queries.
Statistics as in the tables (paired query-level bootstrap 95% CI, B = 5,000; sign-flip permutation p, B = 20,000;
seed 20261003).

-> results/kg/slice_gated_arm_113_<date>.json, slice_gated_arm_113_rows_<date>.tex
"""
import collections
import datetime
import json
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts", "retrieval"))
sys.path.insert(0, os.path.join(ROOT, "queries"))
from pancreas_subsite import pancreas_subsite                            # noqa: E402
import retrieval_core_local as core                                     # noqa: E402
import retrieval_tables_789 as T                                        # noqa: E402
import retrieval_core_variants as V                                     # noqa: E402
import query_suite_eval as Q                                            # noqa: E402

MASKS = os.environ.get("SLICE_GATED_MASKS", "/scratch/ud3d4/acm_data/masks_predicted_113_slice_gated")
DATE = os.environ.get("SG_DATE", datetime.date.today().isoformat())
CORP_OUT = os.path.join(ROOT, "corpora", f"slice_gated_{DATE}")
RES_JSON = os.path.join(ROOT, "results", "kg", f"slice_gated_arm_113_{DATE}.json")
RES_TEX = os.path.join(ROOT, "results", "kg", f"slice_gated_arm_113_rows_{DATE}.tex")
B_BOOT, B_PERM, SEED = 5000, 20000, 20261003
CFG = {"kits": {"organ": "kidney"}, "lits": {"organ": "liver"}, "msd": {"organ": "pancreas"}}
AXES = ("burden_cat", "multiplicity", "containment", "anatomic_location")


def burden_cat(v, t1, t2):
    return "low" if v < t1 else ("high" if v >= t2 else "medium")


def build_records(frozen):
    """frozen: case_id -> re-issued predicted record (for LiTS spacing and the case list)."""
    out, per_ds = {}, collections.defaultdict(list)
    for cid, fr in frozen.items():
        ds = fr["dataset"]; organ = CFG[ds]["organ"]
        side = json.load(open(f"{MASKS}/{ds}/{cid}.json"))
        nii = nib.load(f"{MASKS}/{ds}/{cid}.nii.gz")
        m = np.asarray(nii.dataobj).astype(np.uint8)
        tmask = m == 2
        if ds == "lits":
            sp = fr["spacing_mm"]
            vox_cm3 = sp[0] * sp[1] * sp[2] * 4 / 1000.0          # 256^2 slab grid of the 512^2 volume, as the frozen corpus
            aff = np.diag([sp[0] * 2, sp[1] * 2, sp[2], 1.0])
        else:
            aff = nii.affine
            vox_cm3 = float(abs(np.linalg.det(aff[:3, :3]))) / 1000.0
        tvox, ovox, inside = side["tumor_vox"], side["organ_vox"], side["overlap_vox"]
        has_tumor = tvox > 0
        mult = "multifocal" if (has_tumor and ndimage.label(tmask)[1] >= 2) else ("solitary" if has_tumor else "none")
        contain = ("contained" if (has_tumor and inside / tvox >= 0.90) else ("boundary" if has_tumor else "none"))
        loc, rule = "na", "not a pancreas entry: head/body/tail does not apply"
        if organ == "pancreas":
            r = pancreas_subsite((m == 1) | tmask, tmask, aff)
            loc, rule = r["site"], f"pancreas_subsite (corrected rule): {r.get('reason', 'f_lr=%.3f' % r.get('f_lr', float('nan')))}"
        rec = {"case_id": cid, "dataset": ds, "observed_organs": [organ], "granularity": "volume",
               "organs": {organ: {"present": True, "organ_volume_cm3": round(ovox * vox_cm3, 2), "has_tumor": has_tumor,
                                  "tumor_volume_cm3": round(tvox * vox_cm3, 2), "tumor_voxels": tvox,
                                  "burden_cat": None, "multiplicity": mult, "containment": contain,
                                  "anatomic_location": loc, "anatomic_location_rule": rule, "size_cat": "unknown",
                                  "dice_organ_gt": side["dice_organ_gt"], "dice_tumor_gt": side["dice_tumor_gt"]}}}
        if ds == "lits":
            rec["spacing_mm"], rec["msd_task03_id"] = fr["spacing_mm"], fr.get("msd_task03_id")
        out[cid] = rec; per_ds[ds].append(cid)
    tert = {}
    for ds, ids in per_ds.items():                          # the frozen tertile code: sorted voxel counts, index n//3 and 2n//3
        tvols = sorted(out[c]["organs"][CFG[ds]["organ"]]["tumor_voxels"] for c in ids if out[c]["organs"][CFG[ds]["organ"]]["tumor_voxels"] > 0)
        t1 = tvols[len(tvols) // 3] if tvols else 1
        t2 = tvols[2 * len(tvols) // 3] if tvols else 2
        tert[ds] = [t1, t2]
        for c in ids:
            p = out[c]["organs"][CFG[ds]["organ"]]
            p["burden_cat"] = burden_cat(p["tumor_voxels"], t1, t2) if p["has_tumor"] else "none"
    return out, tert


def fidelity(pred, gt, P, ids):
    """Organ / tumor volume r and MAPE vs the reference masks; categorical agreement vs the P reference records."""
    out = {}
    for ds in ("kits", "lits", "msd", "all"):
        sel = [c for c in ids if ds == "all" or pred[c]["dataset"] == ds]
        o = CFG[pred[sel[0]]["dataset"]]["organ"] if ds != "all" else None
        org = lambda c: CFG[pred[c]["dataset"]]["organ"]
        vp = np.array([pred[c]["organs"][org(c)]["organ_volume_cm3"] for c in sel]); vg = np.array([gt[c]["organs"][org(c)]["organ_volume_cm3"] for c in sel])
        both = [c for c in sel if pred[c]["organs"][org(c)]["has_tumor"] and gt[c]["organs"][org(c)]["has_tumor"]]
        tp = np.array([pred[c]["organs"][org(c)]["tumor_volume_cm3"] for c in both]); tg = np.array([gt[c]["organs"][org(c)]["tumor_volume_cm3"] for c in both])
        agree = {k: sum(pred[c]["organs"][org(c)].get(k) == P[c]["organs"][org(c)].get(k) for c in sel) for k in AXES[:3]}
        panc = [c for c in sel if org(c) == "pancreas"]
        agree["anatomic_location"] = sum(pred[c]["organs"]["pancreas"].get("anatomic_location") == P[c]["organs"]["pancreas"].get("anatomic_location") for c in panc)
        all4 = sum(all(pred[c]["organs"][org(c)].get(k) == P[c]["organs"][org(c)].get(k) for k in (AXES if org(c) == "pancreas" else AXES[:3])) for c in sel)
        r = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 4) if len(a) > 2 else None
        mape = lambda a, b: round(float(np.mean(np.abs(a - b) / (b + 1e-6)) * 100), 1) if len(a) else None
        out[ds] = {"n": len(sel), "organ_volume_r": r(vp, vg), "organ_volume_MAPE_pct": mape(vp, vg),
                   "n_tumor_both": len(both), "tumor_volume_r": r(tp, tg), "tumor_volume_MAPE_pct": mape(tp, tg),
                   "has_tumor_concordance": sum(pred[c]["organs"][org(c)]["has_tumor"] == gt[c]["organs"][org(c)]["has_tumor"] for c in sel),
                   "predicted_misses": [c for c in sel if gt[c]["organs"][org(c)]["has_tumor"] and not pred[c]["organs"][org(c)]["has_tumor"]],
                   "axis_agreement": agree, "n_pancreas": len(panc), "all_axes_agree": all4,
                   "mean_dice_organ": round(float(np.mean([pred[c]["organs"][org(c)]["dice_organ_gt"] for c in sel if pred[c]["organs"][org(c)].get("dice_organ_gt") is not None])), 3) if "dice_organ_gt" in pred[sel[0]]["organs"][org(sel[0])] else None,
                   "mean_dice_tumor": round(float(np.mean([pred[c]["organs"][org(c)]["dice_tumor_gt"] for c in sel if pred[c]["organs"][org(c)].get("dice_tumor_gt") is not None])), 3) if "dice_tumor_gt" in pred[sel[0]]["organs"][org(sel[0])] else None}
    return out


def paired(a, b, rng, key="ap"):
    keys = sorted(set(a) & set(b))
    dif = np.array([a[k][key] - b[k][key] for k in keys])
    obs = float(dif.mean())
    boots = [dif[rng.integers(0, len(dif), len(dif))].mean() for _ in range(B_BOOT)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(B_PERM, len(dif)))
    p = float((np.sum(np.abs((signs * dif).mean(axis=1)) >= abs(obs)) + 1) / (B_PERM + 1))
    return {"n_common": len(keys), "delta": round(obs, 3), "ci95": [round(float(lo), 3), round(float(hi), 3)], "p_raw": p}


def holm_stepdown(raw):
    items = sorted(raw.items(), key=lambda kv: kv[1])
    m, run, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = round(run, 5)
    return out


def fp(p):
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"${m.rstrip('0').rstrip('.')}\\times10^{{{int(e)}}}$"


def write_tex(out, path=None):
    """LaTeX rows in the CMPB Table P.5 layout (2026-11-30): the tumors-found column prints the count only (the caption
    gives n), the sub-site agreement prints the count only (the caption gives the MSD n), and the query block prints
    N_T / N_F / N_U for both arms."""
    rows, arm_c = out["retrieval_primary"]["rows"], out["retrieval_primary"]["slice_gated_minus_semi_oracle"]
    n_panc = out["fidelity"]["slice_gated"]["all"]["n_pancreas"]
    tex = [f"% Text-prompted, slice-gated arm through the pipeline, scripts/kg/slice_gated_arm_113.py, {out['date']}.",
           "% Block 1 (fidelity, per collection and pooled): n & organ-volume r & MAPE & tumor-volume r & MAPE (n) & tumors found (count) & burden / multiplicity / containment / sub-site agreement (counts) & all axes & organ Dice & tumor Dice",
           f"% Caption: tumors found out of n; sub-site agreement over the MSD cases (n = {n_panc}).",
           "% Block 2 (query suite): family & N_T / N_F / N_U & P & R & F1 (slice-gated) & N_T / N_F / N_U & P & R & F1 (semi-oracle, Table 2)",
           "% Block 3 (primary retrieval): configuration & P@5 & P@10 & mAP & nDCG & dmAP vs (ii) [CI] & Holm & semi-oracle mAP"]
    for arm in ("slice_gated", "semi_oracle"):
        tex.append(f"\\multicolumn{{11}}{{l}}{{\\emph{{Fidelity, {arm.replace('_', '-')}}}}} \\\\")
        for ds in ("lits", "kits", "msd", "all"):
            f = out["fidelity"][arm][ds]; a = f["axis_agreement"]
            tex.append(f" {ds} & {f['n']} & {f['organ_volume_r']:.3f} & {f['organ_volume_MAPE_pct']:.1f}\\% & {f['tumor_volume_r']:.3f} & {f['tumor_volume_MAPE_pct']:.1f}\\% ({f['n_tumor_both']}) & "
                       f"{f['has_tumor_concordance']} & {a['burden_cat']} / {a['multiplicity']} / {a['containment']} / {a['anatomic_location']} & {f['all_axes_agree']} & "
                       + (f"{f['mean_dice_organ']:.3f} & {f['mean_dice_tumor']:.3f}" if f['mean_dice_organ'] is not None else "--- & ---") + " \\\\")
    tex.append("\\multicolumn{11}{l}{\\emph{Query suite, slice-gated | semi-oracle}} \\\\")
    for r, s in zip(out["query_suite"]["slice_gated"]["rows"], out["query_suite"]["semi_oracle"]["rows"]):
        g = lambda v: "---" if v is None else f"{v:.3f}"
        tex.append(f" {r['family'][:44]} & {r['N_T']} / {r['N_F']} / {r['N_U']} & {g(r['precision'])} & {g(r['recall'])} & {g(r['F1'])} & "
                   f"{s['N_T']} / {s['N_F']} / {s['N_U']} & {g(s['precision'])} & {g(s['recall'])} & {g(s['F1'])} \\\\")
    m1, m2 = out["query_suite"]["slice_gated"]["macro_over_evaluable"], out["query_suite"]["semi_oracle"]["macro_over_evaluable"]
    tex.append(f" Macro (evaluable families) & & {m1['macro_P']:.3f} & {m1['macro_R']:.3f} & {m1['macro_F1']:.3f} & & {m2['macro_P']:.3f} & {m2['macro_R']:.3f} & {m2['macro_F1']:.3f} \\\\")
    tex.append("\\multicolumn{11}{l}{\\emph{Primary retrieval benchmark, slice-gated records ranking}} \\\\")
    for cfg, r in rows.items():
        c = r.get("dmAP_vs_ii")
        d = "--- & ---" if not c else f"${c['delta']:+.3f}$ [${c['ci95'][0]:+.3f}$, ${c['ci95'][1]:+.3f}$] & {fp(c['p_holm_block'])}"
        tex.append(f" {cfg:7s} & {r['P@5']:.3f} & {r['P@10']:.3f} & {r['mAP']:.3f} & {r['nDCG']:.3f} & {d} & {r['semi_oracle_mAP']:.3f} \\\\")
    tex.append("\\multicolumn{11}{l}{\\emph{Slice-gated $-$ semi-oracle, same configuration}} \\\\")
    for cfg, c in arm_c.items():
        tex.append(f" {cfg:7s} & ${c['delta']:+.3f}$ [${c['ci95'][0]:+.3f}$, ${c['ci95'][1]:+.3f}$] & {fp(c['p_holm_arm'])} \\\\")
    open(path or RES_TEX, "w").write("\n".join(tex) + "\n")


def main():
    core.ORGAN_UNIVERSE = T.UNIVERSE
    semi, q113, P, _ = V.corrected_predicted_113(ROOT)           # the semi-oracle corrected arm (Tables 2-3)
    L = json.load(open(os.path.join(ROOT, "results", "retrieval", "inputs", "relevance_labels_published_corrected_113.json")))
    gt = Q.load("gt")
    sg, tert = build_records(semi)
    os.makedirs(CORP_OUT, exist_ok=True)
    for ds in CFG:
        recs = [sg[c] for c in q113 if sg[c]["dataset"] == ds]
        json.dump({"dataset": ds, "n": len(recs), "arm": "text-prompted, slice-gated (no box)", "date": DATE,
                   "organ_ckpt": "sam3_organ_generic_kg.pth", "tumor_ckpt": "sam3_tumor_generic.pth", "burden_tertiles_voxels": tert[ds],
                   "records": recs}, open(os.path.join(CORP_OUT, f"corpus_predicted_{ds}_slice_gated.json"), "w"), indent=1)
    out = {"note": __doc__, "date": DATE, "seed": SEED, "masks": MASKS, "burden_tertiles_voxels": tert,
           "fidelity": {"slice_gated": fidelity(sg, gt, P, q113), "semi_oracle": fidelity(semi, gt, P, q113)},
           "query_suite": {}, "retrieval_primary": {}}
    for arm, f in out["fidelity"].items():
        a = f["all"]
        print(f"fidelity {arm:12s} organ r={a['organ_volume_r']} MAPE={a['organ_volume_MAPE_pct']}%  tumor r={a['tumor_volume_r']} MAPE={a['tumor_volume_MAPE_pct']}% (n={a['n_tumor_both']})  "
              f"has_tumor {a['has_tumor_concordance']}/113  axes {a['axis_agreement']}  all4 {a['all_axes_agree']}/113  misses {a['predicted_misses']}")

    # ---- query suite (Table 2 families)
    per_org = lambda fn: [(o, (lambda r, o=o: fn(r, o))) for o in Q.ORGANS]
    fams = [("Q2 organ-specific lookup (pooled liver/kidney/pancreas)", per_org(Q.v_organ_lookup)),
            ("Q3 phenotype retrieval: largest burden bin (pooled)", per_org(Q.v_high_bin)),
            ("Q4a compositional: hepatic>5cm AND renal lesion", [("", lambda r: Q.v_compositional(r, "kidney"))]),
            ("Q4b compositional: hepatic>5cm AND splenic lesion", [("", lambda r: Q.v_compositional(r, "spleen"))]),
            ("Q5 cross-organ involvement (>=2 organs)", [("", Q.v_cross_organ)]),
            ("Q7a high tumor burden (observed anatomy)", [("", Q.v_high_burden_any)]),
            ("Q7b multifocal disease in one organ (pooled)", per_org(Q.v_multifocal))]
    pub = {r["family"]: r for r in json.load(open(os.path.join(ROOT, "results", "queries", "query_suite_tab6.json")))["cohort_113"]["rows"]}
    for arm, recs in (("slice_gated", sg), ("semi_oracle", semi)):
        rows = [Q.score(name, inst, recs, gt, q113) for name, inst in fams]
        det = [r for r in rows if r["F1"] is not None]
        macro = {"macro_P": round(sum(r["precision"] for r in det) / len(det), 3), "macro_R": round(sum(r["recall"] for r in det) / len(det), 3),
                 "macro_F1": round(sum(r["F1"] for r in det) / len(det), 3), "n_evaluable_families": len(det)}
        out["query_suite"][arm] = {"rows": rows, "macro_over_evaluable": macro}
        if arm == "semi_oracle":
            out["query_suite"]["semi_oracle_reproduces_table2"] = all(abs(r[k] - pub[r["family"]][k]) < 5e-4 for r in rows for k in ("precision", "recall", "F1") if r[k] is not None)
        print(f"query suite {arm:12s} macro P/R/F1 = {macro['macro_P']} / {macro['macro_R']} / {macro['macro_F1']}")
        for r in rows:
            print(f"   {r['family'][:48]:48s} T/F/U={r['N_T']}/{r['N_F']}/{r['N_U']} P={r['precision']} R={r['recall']} F1={r['F1']}")

    # ---- primary retrieval benchmark (Table 3 block) with the slice-gated records ranking
    core.similarity = V.make_scorer(void_fix=True)
    rel = {q: {b: L["relevance"]["P"][q][b] for b in q113 if b != q} for q in q113}
    relfn = lambda a, b: rel[a["case_id"]][b["case_id"]] == 1
    T.relevant = relfn
    cfgs = {"(i)": (P, "proposed"), "(ii)": (sg, "proposed"), "(iii)": (sg, "coverage_blind"), "(iii')": (sg, "imputed_absent"), "(iv)": (sg, "base")}
    pq = {cfg: T.per_query(sim, P, q113, q113, mode) for cfg, (sim, mode) in cfgs.items()}
    pq_semi = {cfg: T.per_query(semi, P, q113, q113, mode) for cfg, mode in (("(ii)", "proposed"), ("(iii)", "coverage_blind"), ("(iii')", "imputed_absent"), ("(iv)", "base"))}
    exp = json.load(open(os.path.join(ROOT, "results", "retrieval", "inputs", "graph_rows_perquery_published_corrected_2026-10-05.json")))["corrected"]["rows"]
    for cfg, v in pq_semi.items():
        a = T.agg(v)
        assert abs(a["mAP"] - exp[cfg]["mAP"]) < 5e-4, (cfg, a["mAP"], exp[cfg]["mAP"])   # the semi-oracle side IS Table 3
    rng = np.random.default_rng(SEED)
    rows, raw = {}, {}
    for cfg in cfgs:
        rows[cfg] = {"label": {"(i)": "Reference phenotypes, support-restricted (upper bound)", "(ii)": "Slice-gated predicted phenotypes, support-restricted (proposed)",
                               "(iii)": "Slice-gated predicted, coverage-blind", "(iii')": "Slice-gated predicted, imputed absence", "(iv)": "Slice-gated predicted, organ-agnostic baseline"}[cfg],
                     **T.agg(pq[cfg]), "semi_oracle_mAP": T.agg(pq_semi[cfg])["mAP"] if cfg in pq_semi else exp[cfg]["mAP"]}
        if cfg != "(ii)":
            c = paired(pq[cfg], pq["(ii)"], rng); rows[cfg]["dmAP_vs_ii"] = c; raw[cfg] = c["p_raw"]
    for cfg, ph in holm_stepdown(raw).items():
        rows[cfg]["dmAP_vs_ii"]["p_holm_block"] = ph
    arm_c = {cfg: paired(pq[cfg], pq_semi[cfg], rng) for cfg in pq_semi}
    raw_a = {cfg: c["p_raw"] for cfg, c in arm_c.items()}
    for cfg, ph in holm_stepdown(raw_a).items():
        arm_c[cfg]["p_holm_arm"] = ph
    out["retrieval_primary"] = {"rows": rows, "slice_gated_minus_semi_oracle": arm_c,
                                "families": "comparators vs (ii): four contrasts, Holm within the block (as Table 3); slice-gated minus semi-oracle: four contrasts, Holm once"}
    for cfg, r in rows.items():
        c = r.get("dmAP_vs_ii")
        print(f"retrieval {cfg:6s} mAP={r['mAP']:.3f} P@10={r['P@10']:.3f} nDCG={r['nDCG']:.3f}  semi-oracle {r['semi_oracle_mAP']:.3f}" +
              (f"  dmAP vs (ii) {c['delta']:+.3f} {c['ci95']} Holm={c['p_holm_block']}" if c else ""))
    for cfg, c in arm_c.items():
        print(f"  slice-gated - semi-oracle {cfg:6s} dmAP {c['delta']:+.3f} {c['ci95']} p_raw={c['p_raw']:.2g} Holm={c['p_holm_arm']}")
    json.dump(out, open(RES_JSON, "w"), indent=1)

    write_tex(out)
    print(f"-> {RES_JSON}\n-> {RES_TEX}\n-> {CORP_OUT}/")


if __name__ == "__main__":
    if "--tex-only" in sys.argv:                 # --tex-only <results json>: re-emit its rows file (layout changes only)
        jp = sys.argv[-1]
        tp = jp.replace("slice_gated_arm_113_", "slice_gated_arm_113_rows_").replace(".json", ".tex")
        write_tex(json.load(open(jp)), tp)
        print(f"-> {tp}")
    else:
        main()
