#!/usr/bin/env python3
"""Semi-synthetic cross-organ recall (CMPB revision, study lead's item 2 / original item 4, 2026-11-27).

The corpus holds no reference case with lesions in two organs, so Q4a, Q4b and Q5 are evaluated on specificity only.
This script builds composite records by joining records of DIFFERENT organs and scores the three multi-organ families
on them.  It is a test of the three-valued logic on records the pipeline already produced, not of the imaging: every
organ entry of a composite is an unmodified shipped phenotype record, and the system side and the reference side of a
composite are joined from the same source cases.

Construction rule
  A composite joins two organ records of two different source cases.  Its observability set is the union of the two
  sources' observability sets, its organ table is the union of their organ entries, its dataset tag is "composite".
  Each composite exists twice, built the same way: the SYSTEM record joins the sources' predicted records (the
  semi-oracle phenotypes behind Tables 2-5), the REFERENCE record joins the sources' reference records.
  A liver record of a LiTS case joined with a kidney record of a KiTS23 case therefore observes {liver, kidney} with
  the LiTS liver phenotype and the KiTS23 kidney phenotype, on both sides.

  Set A, two lesions (reference positive for Q5).  Every unordered pair of single-organ reference-evaluable cases from
      two different collections: LiTS liver (21) x KiTS23 kidney (36) = 756, LiTS liver x MSD pancreas (56) = 1,176,
      KiTS23 kidney x MSD pancreas = 2,016; 3,948 composites.  All 113 single-organ cases carry a lesion in the
      reference; the predicted side misses it in 4 (1 kidney, 3 pancreas), which is the imaging error the system
      side inherits.
  Set B, one lesion (reference negative for Q4a/Q4b where determinate; Q5 is indeterminate on every one-lesion
      composite under the fixed rule, because the two unobserved organs of A_Q5 could carry the second lesion).  Each single-organ case (113)
      joined with a lesion-free organ VIEW of a FLARE23 case: the view keeps that one organ's entry and observes only
      it (exactly the restricted view of Table E.5).  A FLARE23 organ enters as a partner only if it is observed and
      lesion-free in BOTH the predicted record (corpora/corpus_predicted_flare23.json, 576 cases) and the reference
      record (corpora/corpus_flare23_kg.json), so the reference says "no lesion there" and the system agrees; the
      view organ ranges over liver, kidney, pancreas and spleen, excluding the single-organ case's own organ.
      The count is printed by the script and written to the JSON (it depends only on the shipped records).
  Nothing is sampled; the construction is exhaustive and deterministic.

Families (queries/query_suite_eval.py): Q4a hepatic lesion > 65.4 cm3 AND renal lesion; Q4b hepatic lesion
> 65.4 cm3 AND splenic lesion; Q5 lesions in >= 2 organs of A_Q5 (rule fixed 2026-12-01: F only when the lesions found
plus the organs unobserved cannot reach two, so a two-organ composite is never F on Q5; a predicted-side miss on
Set A now gives U, not F, and the Q5 recall over determinate pairs is 1.000 by construction. The informative Set A
numbers are N_T / n, the share of composites where both lesions are found: 0.972, 0.946, 0.920, the 2026-11-28
recall values, and the indeterminate rate N_U / n).  Verdicts T / F over observed anatomy, U where the condition
touches an organ the composite does not observe.  Reference verdict = the same function on the reference composite.

Metrics per set, organ pair and family: system N_T / N_F / N_U, reference T / F / U, TP / FP / FN / TN over pairs
where both sides are determinate, precision, recall, specificity, F1, indeterminate rate.  Recall and specificity
carry a 95% CI from a source-level bootstrap (the lists of source records on each side of the join are resampled
with replacement, B = 5,000, seed 20261003), since composites that share a source are not independent.

-> results/queries/composites_cross_organ_<date>.json, composites_cross_organ_rows_<date>.tex
"""
import collections
import datetime
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE)
import query_suite_eval as Q                                    # noqa: E402

ROOT = os.path.abspath(os.path.join(_HERE, ".."))
DATE = os.environ.get("COMPOSITES_DATE", datetime.date.today().isoformat())
OUT = os.path.join(ROOT, "results", "queries", f"composites_cross_organ_{DATE}.json")
TEX = os.path.join(ROOT, "results", "queries", f"composites_cross_organ_rows_{DATE}.tex")
B_BOOT, SEED = 5000, 20261003
FAMILIES = [("Q4a", "Hepatic lesion $>$ 65.4 cm$^3$ $\\wedge$ renal lesion", lambda r: Q.v_compositional(r, "kidney")),
            ("Q4b", "Hepatic lesion $>$ 65.4 cm$^3$ $\\wedge$ splenic lesion", lambda r: Q.v_compositional(r, "spleen")),
            ("Q5", "Cross-organ involvement ($\\geq$ 2 organs)", Q.v_cross_organ)]
VIDX = {"T": 0, "F": 1, "U": 2}            # outcome code = 3 * system + reference; TP 0, FP 1, FN 3, TN 4
ORGANS = ["liver", "kidney", "pancreas", "spleen"]


def join(a, b):
    assert not (set(a["observed_organs"]) & set(b["observed_organs"]))
    return {"case_id": f"{a['case_id']}+{b['case_id']}", "dataset": "composite",
            "observed_organs": sorted(set(a["observed_organs"]) | set(b["observed_organs"])),
            "organs": {**a["organs"], **b["organs"]}}


def view(rec, organ):
    return {**rec, "observed_organs": [organ], "organs": {organ: rec["organs"][organ]}}


def outcome(vs, vr):
    return 3 * VIDX[vs] + VIDX[vr]


def score_matrix(M):
    """M: outcome codes; counts over all composites, P/R/S/F1 over pairs where both sides are determinate."""
    c = {"TP": int(np.sum(M == 0)), "FP": int(np.sum(M == 1)), "FN": int(np.sum(M == 3)), "TN": int(np.sum(M == 4))}
    n = int(M.size)
    sysv = M // 3
    refv = M % 3
    r = lambda x: None if x is None else round(x, 3)
    P = c["TP"] / (c["TP"] + c["FP"]) if c["TP"] + c["FP"] else None
    R = c["TP"] / (c["TP"] + c["FN"]) if c["TP"] + c["FN"] else None
    S = c["TN"] / (c["TN"] + c["FP"]) if c["TN"] + c["FP"] else None
    F1 = 2 * P * R / (P + R) if P and R else (0.0 if P is not None and R is not None else None)
    return {"n_composites": n, **c,
            "N_T": int(np.sum(sysv == 0)), "N_F": int(np.sum(sysv == 1)), "N_U": int(np.sum(sysv == 2)),
            "ref_T": int(np.sum(refv == 0)), "ref_F": int(np.sum(refv == 1)), "ref_U": int(np.sum(refv == 2)),
            "precision": r(P), "recall": r(R), "specificity": r(S), "F1": r(F1),
            "indet_rate": r(float(np.sum(sysv == 2)) / n) if n else None}


def boot_ci(M, rng, stat):
    """Source-level bootstrap: resample rows (side-1 sources) and columns (side-2 sources) with replacement."""
    vals = []
    nr, nc = M.shape
    for _ in range(B_BOOT):
        S = M[rng.integers(0, nr, nr)][:, rng.integers(0, nc, nc)]
        tp, fp, fn, tn = (np.sum(S == k) for k in (0, 1, 3, 4))
        v = (tp / (tp + fn) if tp + fn else np.nan) if stat == "recall" else (tn / (tn + fp) if tn + fp else np.nan)
        vals.append(v)
    vals = np.array(vals, float)
    if np.all(np.isnan(vals)):
        return None
    return [round(float(np.nanpercentile(vals, 2.5)), 3), round(float(np.nanpercentile(vals, 97.5)), 3)]


def main():
    pred, gt = Q.load("predicted"), Q.load("gt")
    ids = [i for i in pred if i in gt]
    by_organ = collections.defaultdict(list)
    for i in ids:
        by_organ[pred[i]["observed_organs"][0]].append(i)
    pf = {r["case_id"]: r for r in json.load(open(os.path.join(ROOT, "corpora", "corpus_predicted_flare23.json")))["records"]}
    kg = {r["case_id"]: r for r in json.load(open(os.path.join(ROOT, "corpora", "corpus_flare23_kg.json")))["records"]}
    common = sorted(set(pf) & set(kg))
    assert len(common) == len(pf), (len(common), len(pf))
    # lesion-free partner views per organ: observed and lesion-free on both sides
    free = {o: [c for c in common
                if o in pf[c]["organs"] and o in kg[c]["organs"]
                and not pf[c]["organs"][o]["has_tumor"] and not kg[c]["organs"][o]["has_tumor"]] for o in ORGANS}

    out = {"note": __doc__, "date": DATE, "seed": SEED, "B_boot": B_BOOT,
           "sources": {"single_organ_cases": {o: len(v) for o, v in by_organ.items()},
                       "flare23_lesion_free_views": {o: len(v) for o, v in free.items()},
                       "spleen_lesions_in_any_record": sum(1 for c in common if kg[c]["organs"].get("spleen", {}).get("has_tumor"))},
           "sets": {}}
    rng = np.random.default_rng(SEED)
    rows_tex = []

    def run_block(set_name, pair_name, left_ids, right_builder, right_ids):
        """right_builder(rid) -> (system record, reference record) for the right side."""
        blk = {"n_left": len(left_ids), "n_right": len(right_ids), "n_composites": len(left_ids) * len(right_ids), "families": {}}
        for fid, flabel, fn in FAMILIES:
            M = np.empty((len(left_ids), len(right_ids)), dtype=np.int8)
            for i, l in enumerate(left_ids):
                for j, rid in enumerate(right_ids):
                    rs, rr = right_builder(rid)
                    M[i, j] = outcome(fn(join(pred[l], rs)), fn(join(gt[l], rr)))
            sc = score_matrix(M)
            sc["recall_ci95"] = boot_ci(M, rng, "recall") if sc["recall"] is not None else None
            sc["specificity_ci95"] = boot_ci(M, rng, "specificity") if sc["specificity"] is not None else None
            blk["families"][fid] = {"label": flabel, **sc}
        out["sets"].setdefault(set_name, {})[pair_name] = blk
        print(f"{set_name} | {pair_name:28s} n={blk['n_composites']:>6,}  " + "  ".join(
            f"{fid}: R={v['recall']} S={v['specificity']} U={v['indet_rate']}" for fid, v in blk["families"].items()))
        return blk

    # ---- Set A: two lesions
    missed = sorted(i for i in ids if not pred[i]["organs"][pred[i]["observed_organs"][0]]["has_tumor"])
    out["sources"]["predicted_side_missed_lesion"] = missed
    for a, b in (("liver", "kidney"), ("liver", "pancreas"), ("kidney", "pancreas")):
        blk = run_block("A_two_lesions", f"{a} x {b}", by_organ[a], lambda rid: (pred[rid], gt[rid]), by_organ[b])
        # every false negative or abstention of Set A must contain a predicted-side miss (the logic itself never
        # loses a positive); under the fixed Q5 rule the misses surface as U, not F
        for fid, flabel, fn in FAMILIES:
            n_fn_with_miss = sum(1 for l in by_organ[a] for rr in by_organ[b]
                                 if fn(join(gt[l], gt[rr])) == "T" and fn(join(pred[l], pred[rr])) == "F"
                                 and (l in missed or rr in missed))
            n_u_with_miss = sum(1 for l in by_organ[a] for rr in by_organ[b]
                                if fn(join(gt[l], gt[rr])) == "T" and fn(join(pred[l], pred[rr])) == "U"
                                and (l in missed or rr in missed))
            n_u_ref_T = sum(1 for l in by_organ[a] for rr in by_organ[b]
                            if fn(join(gt[l], gt[rr])) == "T" and fn(join(pred[l], pred[rr])) == "U")
            assert n_fn_with_miss == blk["families"][fid]["FN"], (a, b, fid, n_fn_with_miss, blk["families"][fid]["FN"])
            assert n_u_with_miss == n_u_ref_T, (a, b, fid, n_u_with_miss, n_u_ref_T)
            blk["families"][fid]["FN_all_contain_a_predicted_miss"] = True
            blk["families"][fid]["U_on_reference_T"] = n_u_ref_T
            blk["families"][fid]["U_all_contain_a_predicted_miss"] = True
            blk["families"][fid]["T_rate"] = round(blk["families"][fid]["N_T"] / blk["n_composites"], 3)
    # ---- Set B: one lesion
    for a in ("liver", "kidney", "pancreas"):
        for v in ORGANS:
            if v == a:
                continue
            run_block("B_one_lesion", f"{a} x {v}-free view", by_organ[a],
                      lambda rid, v=v: (view(pf[rid], v), view(kg[rid], v)), free[v])

    # ---- pooled rows per set and family (counts summed; CIs from the per-block bootstrap are not pooled)
    for set_name, blocks in out["sets"].items():
        pooled = {}
        for fid, flabel, _ in FAMILIES:
            keys = ("TP", "FP", "FN", "TN", "N_T", "N_F", "N_U", "ref_T", "ref_F", "ref_U", "n_composites")
            c = {k: sum(b["families"][fid][k] for b in blocks.values()) for k in keys}
            r = lambda x: None if x is None else round(x, 3)
            P = c["TP"] / (c["TP"] + c["FP"]) if c["TP"] + c["FP"] else None
            R = c["TP"] / (c["TP"] + c["FN"]) if c["TP"] + c["FN"] else None
            S = c["TN"] / (c["TN"] + c["FP"]) if c["TN"] + c["FP"] else None
            pooled[fid] = {"label": flabel, **c,
                           "precision": r(P), "recall": r(R), "specificity": r(S), "indet_rate": r(c["N_U"] / c["n_composites"])}
        out["sets"][set_name]["_pooled"] = pooled
    out["counts"] = {s: sum(b["n_composites"] for k, b in blocks.items() if k != "_pooled") for s, blocks in out["sets"].items()}
    json.dump(out, open(OUT, "w"), indent=1)

    # ---- LaTeX rows
    def fmt(x):
        return "---" if x is None else f"{x:.3f}"

    def ci(x):
        return "" if not x else f" [{x[0]:.3f}, {x[1]:.3f}]"

    tex = [f"% Semi-synthetic cross-organ composites (test of the logic, not of the imaging); emitted by queries/query_suite_composites.py, {DATE}.",
           "% Columns: pair & n composites & Q & sys N_T & N_F & N_U & ref T & ref F & recall [95% CI] & specificity [95% CI]"]
    for set_name, title in (("A_two_lesions", "Set A: two lesions (one per organ record)"), ("B_one_lesion", "Set B: one lesion + a lesion-free organ view")):
        tex.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{title}; {out['counts'][set_name]:,} composites}}}} \\\\")
        for pair, blk in out["sets"][set_name].items():
            if pair == "_pooled":
                continue
            for fid, v in blk["families"].items():
                tex.append(f" {pair} & {blk['n_composites']:,} & {fid} & {v['N_T']:,} & {v['N_F']:,} & {v['N_U']:,} & {v['ref_T']:,} & {v['ref_F']:,} & "
                           f"{fmt(v['recall'])}{ci(v['recall_ci95'])} & {fmt(v['specificity'])}{ci(v['specificity_ci95'])} \\\\")
        for fid, v in out["sets"][set_name]["_pooled"].items():
            tex.append(f" \\emph{{pooled}} & {v['n_composites']:,} & {fid} & {v['N_T']:,} & {v['N_F']:,} & {v['N_U']:,} & {v['ref_T']:,} & {v['ref_F']:,} & "
                       f"{fmt(v['recall'])} & {fmt(v['specificity'])} \\\\")
    open(TEX, "w").write("\n".join(tex) + "\n")
    print(f"counts: {out['counts']}  sources: {out['sources']}")
    print(f"-> {OUT}\n-> {TEX}")


if __name__ == "__main__":
    main()
