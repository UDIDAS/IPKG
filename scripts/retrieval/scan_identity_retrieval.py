#!/usr/bin/env python3
"""Scan-identity retrieval (CMPB revision, study lead's item 1, 2026-11-27).

A relevance standard that does not depend on the ranker's own axes: on the pool BEFORE de-duplication
(113 single-organ queries + the 1,312 FLARE23 KG records of corpora/corpus_flare23_kg.json), every query that
has a FLARE23 twin (the same scan re-shared; 112 of 113, results/audit/flare23_twin_census_complete_2026-10-03.json)
is run with that twin as the ONLY relevant candidate.  Reported per configuration (ii), (iii), (iii'), (iv):

  rank        1-based rank of the twin under the pipeline's ranking (stable sort on -score over the Table 4 (stress test)
              candidate order, i.e. exactly the order the published tables use);
  best/worst  the rank range the twin can take inside its tie: best = 1 + #(score > twin), worst = #(score >= twin);
  tie width   #(candidates whose score equals the twin's score), the twin included;
  MRR         mean reciprocal rank;  recall@10  fraction of queries whose twin is in the top 10.
  MRR / recall@10 are also given at the tie midpoint (rank = best + (width - 1) / 2), the expectation under a
  random tie-break, so the reader sees how much of the stable-sort number is tie order.

Two candidate sets: the full pre-dedup pool (1,424 candidates, the query itself excluded) and the FLARE23 records
only (1,312).  Two queries have two twins (case_00175, pancreas_107: both re-shares are in the corpus); the better
ranked twin is scored and the fact is recorded.  case_00146 has no twin and is not scored.

Scoring = the manuscript's corrected arm (the scorer every published table rests on): the 2026-10-01 re-issued
predicted records with the P sub-site word on the predicted side (retrieval_core_variants.corrected_predicted_113,
the records that reproduce the exported corrected rows cell for cell) and the void fix (retrieval_core_variants,
void_fix=True), under the Table 4 (stress test) universe; nothing in the existing tables is recomputed.  (The 2026-11-28 first
run used the delivered scorer and the original corpora; the top-tie-group membership of the twins is the same under
both, since containment cannot agree either way and the void sub-site is dropped for every candidate alike.)

Two diagnostics the study lead asked for (2026-11-28), written to the JSON:
  twin_miss_diagnosis    why a twin misses the top tie group within FLARE23: for every twinned query the axes on which
                         the twin disagrees (burden, multiplicity), and for each disagreement its cause -
                         cut-points: the query's own predicted tumor volume falls in the twin's burden class under
                           the FLARE23 bins (5.44 / 19.2 cm3, corpus-wide), so the two sides disagree only because
                           the single-organ corpora bin burden by within-collection voxel tertiles;
                         predicted mask: the query's REFERENCE record (reference mask) agrees with the twin on the
                           axis, the predicted record does not;
                         annotation: reference and twin disagree too (the single-organ reference label and the
                           FLARE23 label of the same scan differ on the axis; for burden the reference volume differs
                           from the twin's by more than a bin).
  flare23_containment    what the FLARE23 records carry on the containment and sub-site axes: the retrieval pool
                         records (corpora/corpus_flare23_kg.json, reference-derived) against the 576-case predicted
                         corpus of the reasoning suite (corpora/corpus_predicted_flare23.json).  Stats as in the final rows: contrasts vs (ii) on per-query reciprocal rank
(stable), paired query-level bootstrap 95% CI (B = 5,000), two-sided sign-flip permutation p (B = 20,000,
p = (k + 1) / (B + 1)), seed 20261003, Holm step-down once over the family of six contrasts
(three comparators x two candidate sets).  recall@10 contrasts are reported raw.

-> results/retrieval/scan_identity/scan_identity_<date>.json, scan_identity_rows_<date>.tex
"""
import collections
import datetime
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import retrieval_core_local as core                      # noqa: E402
import retrieval_tables_789 as T                         # noqa: E402

B_BOOT, B_PERM, SEED = 5000, 20000, 20261003
DATE = os.environ.get("SCAN_IDENTITY_DATE", datetime.date.today().isoformat())
OUT_DIR = os.path.join(ROOT, "results", "retrieval", "scan_identity")
CENSUS = os.path.join(ROOT, "results", "audit", "flare23_twin_census_complete_2026-10-03.json")
FLARE = os.path.join(ROOT, "corpora", "corpus_flare23_kg.json")
MODES = {"(ii)": "proposed", "(iii)": "coverage_blind", "(iii')": "imputed_absent", "(iv)": "base"}
LABEL = {"(ii)": "Predicted phenotypes, support-restricted (proposed)",
         "(iii)": "Predicted, coverage-blind (one-sided organs $=$ mismatch)",
         "(iii')": "Predicted, imputed absence (one-sided organs may agree)",
         "(iv)": "Predicted, organ-agnostic baseline"}


def twin_rank(sim, qi, cids, mode, twins):
    """Rank statistics of the best-ranked twin under the pipeline's stable sort."""
    cands = []
    for bi in cids:
        if bi == qi:
            continue
        s = core.similarity(sim[qi], sim[bi], mode)
        if s is None:
            continue
        cands.append((s, bi))
    cands.sort(key=lambda x: -x[0])                      # stable: candidate order breaks ties, as in the tables
    pos = {bi: i + 1 for i, (_, bi) in enumerate(cands)}
    ranked = [t for t in twins if t in pos]
    if not ranked:                                       # twin incomparable (only possible under (ii)) -> not ranked
        return {"rank": None, "best": None, "worst": None, "tie_width": None, "n_ranked": len(cands),
                "twin": None, "twin_score": None}
    t = min(ranked, key=lambda x: pos[x])
    sc = [s for s, _ in cands]
    ts = dict((bi, s) for s, bi in cands)[t]
    gt_ = sum(1 for s in sc if s > ts)
    ge_ = sum(1 for s in sc if s >= ts)
    return {"rank": pos[t], "best": gt_ + 1, "worst": ge_, "tie_width": ge_ - gt_, "n_ranked": len(cands),
            "twin": t, "twin_score": round(ts, 6)}


def summarize(per_q):
    r = np.array([v["rank"] for v in per_q.values()], float)
    mid = np.array([v["best"] + (v["tie_width"] - 1) / 2 for v in per_q.values()], float)
    w = np.array([v["tie_width"] for v in per_q.values()], float)
    q = lambda a, p: float(np.percentile(a, p, method="nearest"))   # IQR on observed ranks, no interpolation
    return {"n_queries": len(per_q),
            "MRR": round(float(np.mean(1 / r)), 3), "recall@10": round(float(np.mean(r <= 10)), 3),
            "MRR_tie_midpoint": round(float(np.mean(1 / mid)), 3), "recall@10_tie_midpoint": round(float(np.mean(mid <= 10)), 3),
            "rank_median": float(np.median(r)), "rank_IQR": [q(r, 25), q(r, 75)], "rank_min": float(r.min()), "rank_max": float(r.max()),
            "rank_eq_1": int(np.sum(r == 1)),
            "tie_width_median": float(np.median(w)), "tie_width_IQR": [q(w, 25), q(w, 75)], "tie_width_max": float(w.max()),
            "tie_width_eq_1": int(np.sum(w == 1))}


def paired(a, b, rng):
    keys = sorted(set(a) & set(b))
    dif = np.array([a[k] - b[k] for k in keys])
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


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--finding-weighted", action="store_true",
                    help="score with the finding-weighted variant on top of the corrected arm (void fix on); outputs carry "
                         "the suffix _finding_weighted")
    ap.add_argument("--containment-void", action="store_true",
                    help="drop an underived containment (has_tumor with \"none\", the FLARE23 pool records) as a void axis "
                         "(study lead, 2026-12-01); outputs carry the suffix _containment_void")
    args = ap.parse_args()
    import retrieval_core_variants as V
    core.similarity = V.make_scorer(void_fix=True, finding_weighted=args.finding_weighted, containment_void=args.containment_void)
    suffix = ("_finding_weighted" if args.finding_weighted else "") + ("_containment_void" if args.containment_void else "")
    os.makedirs(OUT_DIR, exist_ok=True)
    core.ORGAN_UNIVERSE = T.UNIVERSE
    pred, q113, P, n_graft = V.corrected_predicted_113(ROOT)
    flare = {r["case_id"]: r for r in json.load(open(FLARE))["records"]}
    census = json.load(open(CENSUS))
    tw = collections.defaultdict(set)
    for p in census["pairs"]:
        tw[p["public_case"]].add("flare23_" + p["flare23"])
    twins = {qi: sorted(tw[qi] & set(flare)) for qi in q113 if tw[qi] & set(flare)}
    assert len(twins) == 112, len(twins)
    pool = {**pred, **flare}
    cand_sets = {"full_pool": q113 + sorted(flare), "flare23_only": sorted(flare)}

    out = {"note": __doc__, "date": DATE, "seed": SEED, "B_boot": B_BOOT, "B_perm": B_PERM,
           "scorer": core.similarity.__name__,
           "predicted_records": f"reissue_2026-10-01 with the P sub-site word on the predicted side ({n_graft} pancreas entries), the corrected arm",
           "pool": {"n_queries_scored": len(twins), "query_without_twin": sorted(set(q113) - set(twins)),
                    "queries_with_two_twins": {k: v for k, v in twins.items() if len(v) > 1},
                    "n_flare23_records_pre_dedup": len(flare), "n_full_pool": len(q113) + len(flare),
                    "by_dataset": dict(collections.Counter(pred[q]["dataset"] for q in twins))},
           "candidate_sets": {}, "contrasts_vs_ii": {}, "per_query": {}}
    # Record-schema ceiling: the FLARE23 KG records carry containment = "none" and, for the pancreas, sub-site =
    # "unknown" on every tumor-bearing organ, while the single-organ predicted records carry containment and sub-site.
    # Containment therefore cannot agree between a query and its twin, and the void sub-site is dropped from the mean
    # (void fix), so the twin's score is capped at 2/3 for every organ and every FLARE23 record that shares the query's
    # burden and multiplicity ties with it.  Reported so the reader can separate the ranker from the record schema.
    axes = collections.Counter()
    for r in flare.values():
        for o, p in r["organs"].items():
            if p.get("has_tumor"):
                axes["tumor_bearing_organ_entries"] += 1
                axes["containment_none"] += p.get("containment") == "none"
                if o == "pancreas":
                    axes["pancreas_entries"] += 1
                    axes["pancreas_subsite_unknown"] += p.get("anatomic_location") == "unknown"
    agree = {}
    for qi, tws in twins.items():
        o = pred[qi]["observed_organs"][0]
        qp = pred[qi]["organs"][o]
        best = None
        for t in tws:
            tp = flare[t]["organs"].get(o, {})
            a = {k: qp.get(k) == tp.get(k) for k in core.CATS if k in core.organ_cats(o)}
            if best is None or sum(a.values()) > sum(best.values()):
                best = a
        agree[qi] = best
    n_cats = {qi: len(core.organ_cats(pred[qi]["observed_organs"][0])) for qi in twins}
    out["record_schema_ceiling"] = {
        "flare23_axes": dict(axes),
        "twin_score_ceiling": {"liver_kidney": "2/3 (containment cannot agree)",
                               "pancreas": "2/3 under the corrected arm (the void sub-site is dropped by the void fix; containment cannot agree); "
                                           "1/2 under the delivered scorer (sub-site 'unknown' vs a word scores 0)"},
        "queries_twin_agrees_on_burden": sum(a["burden_cat"] for a in agree.values()),
        "queries_twin_agrees_on_multiplicity": sum(a["multiplicity"] for a in agree.values()),
        "queries_twin_agrees_on_both": sum(a["burden_cat"] and a["multiplicity"] for a in agree.values()),
        "queries_twin_at_ceiling": sum(a["burden_cat"] and a["multiplicity"] for a in agree.values()),
        "queries_twin_agrees_on_containment": sum(a["containment"] for a in agree.values()),
        "queries_twin_agrees_on_subsite": sum(a.get("anatomic_location", False) for a in agree.values()),
        "per_query_axis_agreement": agree}
    print("schema ceiling:", {k: v for k, v in out["record_schema_ceiling"].items() if k != "per_query_axis_agreement"})
    out["twin_miss_diagnosis"] = twin_miss_diagnosis(pred, P, flare, twins, agree)
    out["flare23_containment"] = flare23_containment(flare)
    print("twin misses:", {k: v for k, v in out["twin_miss_diagnosis"].items() if k != "per_query"})
    print("FLARE23 containment:", out["flare23_containment"]["summary"])
    rng = np.random.default_rng(SEED)
    raw_p, rr_store = {}, {}
    for cs, cids in cand_sets.items():
        rows = {}
        for cfg, mode in MODES.items():
            pq = {qi: twin_rank(pool, qi, cids, mode, twins[qi]) for qi in twins}
            unranked = [qi for qi, v in pq.items() if v["rank"] is None]
            scored = {qi: v for qi, v in pq.items() if v["rank"] is not None}
            rows[cfg] = {"label": LABEL[cfg], **summarize(scored), "n_twin_unranked": len(unranked)}
            rr_store[(cs, cfg)] = ({qi: 1 / v["rank"] for qi, v in scored.items()},
                                   {qi: float(v["rank"] <= 10) for qi, v in scored.items()})
            out["per_query"][f"{cs} {cfg}"] = pq
            print(f"{cs:13s} {cfg:6s} MRR={rows[cfg]['MRR']:.3f} (mid {rows[cfg]['MRR_tie_midpoint']:.3f})  "
                  f"R@10={rows[cfg]['recall@10']:.3f} (mid {rows[cfg]['recall@10_tie_midpoint']:.3f})  "
                  f"rank med={rows[cfg]['rank_median']:.0f} IQR={rows[cfg]['rank_IQR']}  "
                  f"tie med={rows[cfg]['tie_width_median']:.0f} max={rows[cfg]['tie_width_max']:.0f}  rank1={rows[cfg]['rank_eq_1']}")
        out["candidate_sets"][cs] = rows
        for cfg in ("(iii)", "(iii')", "(iv)"):
            key = f"{cs} {cfg}"
            d_rr = paired(rr_store[(cs, cfg)][0], rr_store[(cs, "(ii)")][0], rng)
            d_r10 = paired(rr_store[(cs, cfg)][1], rr_store[(cs, "(ii)")][1], rng)
            out["contrasts_vs_ii"][key] = {"dMRR": d_rr, "dRecall@10_raw": d_r10}
            raw_p[key] = d_rr["p_raw"]
    for key, ph in holm_stepdown(raw_p).items():
        out["contrasts_vs_ii"][key]["dMRR"]["p_holm_F6"] = ph
    out["family_F6"] = "six dMRR contrasts vs (ii): (iii), (iii'), (iv) on the full pool and on FLARE23-only; one step-down Holm"

    jp = os.path.join(OUT_DIR, f"scan_identity{suffix}_{DATE}.json")
    json.dump(out, open(jp, "w"), indent=1)
    # LaTeX rows: Configuration & twin rank median [IQR] & tie width median [IQR] & MRR (tie-mid) & R@10 (tie-mid) & dMRR [CI] & p
    tex = [f"% Scan-identity retrieval on the pre-de-duplication pool (113 + {len(flare)} FLARE23 records); the query's FLARE23 twin is",
           "% the only relevant candidate; 112 queries. Rank/tie width under the pipeline's stable sort; MRR and R@10 at the stable",
           "% rank with the tie-midpoint value in parentheses. dMRR vs (ii): paired bootstrap 95% CI, sign-flip permutation p, Holm",
           f"% once over F6 (6 contrasts). Emitted by scripts/retrieval/scan_identity_retrieval.py, {DATE}; scorer {core.similarity.__name__}.",
           "% Columns: twin rank median [IQR] & tie width median [IQR] & MRR (mid) & R@10 (mid) & dMRR [95% CI] & p (Holm, F6)"]
    if "twin_miss_diagnosis" in out:                      # printed in the table caption, side by side (CMPB Table P.2 layout)
        t = out["twin_miss_diagnosis"]
        tex.append(f"% Caption: {t['n_in_top_tie_group']} of {t['n_twinned']} twins in the top tie group within FLARE23, {t['n_miss_top_tie_group']} not.")
    for cs, title in (("full_pool", f"Full pre-dedup pool ({len(q113) + len(flare) - 1:,} candidates)"), ("flare23_only", f"FLARE23 candidates only ({len(flare):,})")):
        tex.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for cfg in MODES:
            r = out["candidate_sets"][cs][cfg]
            c = out["contrasts_vs_ii"].get(f"{cs} {cfg}")
            dcol = "--- & ---" if c is None else (
                f"${c['dMRR']['delta']:+.3f}$ [${c['dMRR']['ci95'][0]:+.3f}$, ${c['dMRR']['ci95'][1]:+.3f}$] & {fmt_p(c['dMRR']['p_holm_F6'])}")
            g = lambda v: f"{v:g}"                    # medians of integer ranks: 121 or 125.5, never rounded
            tex.append(f" {cfg:7s} & {r['label']} & {g(r['rank_median'])} [{g(r['rank_IQR'][0])}, {g(r['rank_IQR'][1])}] & "
                       f"{g(r['tie_width_median'])} [{g(r['tie_width_IQR'][0])}, {g(r['tie_width_IQR'][1])}] & "
                       f"{r['MRR']:.3f} ({r['MRR_tie_midpoint']:.3f}) & {r['recall@10']:.3f} ({r['recall@10_tie_midpoint']:.3f}) & {dcol} \\\\")
    tp = os.path.join(OUT_DIR, f"scan_identity_rows{suffix}_{DATE}.tex")
    open(tp, "w").write("\n".join(tex) + "\n")
    print(f"-> {jp}\n-> {tp}")


FLARE_T1, FLARE_T2 = 5.44, 19.2      # cm3 burden terciles of the FLARE23 reference corpus (scripts/kg/build_predicted_corpus_flare23.py)


def flare_bin(p):
    if not p.get("has_tumor"):
        return "none"
    v = p["tumor_volume_cm3"]
    return "low" if v < FLARE_T1 else ("high" if v >= FLARE_T2 else "medium")


def twin_miss_diagnosis(pred, P, flare, twins, agree):
    """Cause of every burden / multiplicity disagreement between a query's predicted record and its twin."""
    per_q, cause_b, cause_m, axes = {}, collections.Counter(), collections.Counter(), collections.Counter()
    vols = collections.defaultdict(list)
    for r in flare.values():
        for ph in r["organs"].values():
            if ph.get("has_tumor"):
                vols[ph["burden_cat"]].append(ph["tumor_volume_cm3"])
    bins = {k: [min(v), max(v), len(v)] for k, v in vols.items()}
    for qi, a in agree.items():
        o = pred[qi]["observed_organs"][0]
        qp, rp = pred[qi]["organs"][o], P[qi]["organs"][o]
        t = max(twins[qi], key=lambda x: sum(qp.get(k) == flare[x]["organs"].get(o, {}).get(k) for k in core.organ_cats(o)))
        tp = flare[t]["organs"][o]
        at_top = a["burden_cat"] and a["multiplicity"]
        d = {"twin": t, "organ": o, "dataset": pred[qi]["dataset"], "in_top_tie_group": bool(at_top),
             "predicted": {k: qp.get(k) for k in ("burden_cat", "multiplicity", "tumor_volume_cm3", "has_tumor")},
             "reference": {k: rp.get(k) for k in ("burden_cat", "multiplicity", "tumor_volume_cm3", "has_tumor")},
             "twin_record": {k: tp.get(k) for k in ("burden_cat", "multiplicity", "tumor_volume_cm3", "has_tumor")}}
        if not at_top:
            key = ("burden" if not a["burden_cat"] else "") + ("+" if not a["burden_cat"] and not a["multiplicity"] else "") + ("multiplicity" if not a["multiplicity"] else "")
            axes[key] += 1
        if not a["burden_cat"]:
            if flare_bin(qp) == tp["burden_cat"]:
                c = "cut-points"
            elif flare_bin(rp) == tp["burden_cat"]:
                c = "predicted mask"
            else:
                c = "annotation"
            d["burden_cause"] = c
            cause_b[c] += 1
            cause_b[f"{c} | {pred[qi]['dataset']}"] += 1
        if not a["multiplicity"]:
            c = "predicted mask" if rp.get("multiplicity") == tp.get("multiplicity") else "annotation"
            d["multiplicity_cause"] = c
            d["multiplicity_change"] = f"{qp.get('multiplicity')} -> {tp.get('multiplicity')}"
            cause_m[c] += 1
            cause_m[f"{c} | {pred[qi]['dataset']}"] += 1
        per_q[qi] = d
    n_miss = sum(1 for d in per_q.values() if not d["in_top_tie_group"])
    ref_close = sum(1 for d in per_q.values()
                    if abs(d["reference"]["tumor_volume_cm3"] - d["twin_record"]["tumor_volume_cm3"]) <= 0.05 * max(d["twin_record"]["tumor_volume_cm3"], 1e-6))
    return {"n_twinned": len(per_q), "n_in_top_tie_group": len(per_q) - n_miss, "n_miss_top_tie_group": n_miss,
            "miss_by_disagreeing_axes": dict(axes),
            "burden_disagreements": sum(1 for d in per_q.values() if "burden_cause" in d), "burden_cause": dict(cause_b),
            "multiplicity_disagreements": sum(1 for d in per_q.values() if "multiplicity_cause" in d), "multiplicity_cause": dict(cause_m),
            "flare23_burden_bins_cm3": bins, "flare23_cutpoints_cm3": [FLARE_T1, FLARE_T2],
            "single_organ_burden_rule": "within-collection voxel-count tertiles of the predicted tumor masks (scripts/kg/build_predicted_corpus.py)",
            "reference_tumor_volume_within_5pct_of_twin": ref_close,
            "per_query": per_q}


def flare23_containment(flare):
    """Containment and sub-site on the FLARE23 records: retrieval pool (reference-derived) vs the 576-case predicted corpus."""
    def census(recs):
        c = collections.Counter()
        for r in recs:
            for o, ph in r["organs"].items():
                if ph.get("has_tumor"):
                    c[f"containment={ph.get('containment')}"] += 1
                    c["tumor_bearing_organ_entries"] += 1
                    if o == "pancreas":
                        c[f"pancreas_subsite={ph.get('anatomic_location')}"] += 1
        return dict(c)
    dedup = json.load(open(os.path.join(ROOT, "corpora", "reissue_2026-10-03", "corpus_flare23_kg_dedup_1311.json")))["records"]
    predf = json.load(open(os.path.join(ROOT, "corpora", "corpus_predicted_flare23.json")))["records"]
    out = {"retrieval_pool_pre_dedup (corpora/corpus_flare23_kg.json, reference-derived)": {"n_records": len(flare), **census(flare.values())},
           "retrieval_pool_1311 (corpora/reissue_2026-10-03/corpus_flare23_kg_dedup_1311.json)": {"n_records": len(dedup), **census(dedup)},
           "reasoning_suite_predicted (corpora/corpus_predicted_flare23.json)": {"n_records": len(predf), **census(predf)},
           "rule": "containment = 'contained' if >= 90% of the tumor voxels lie inside the organ mask, 'boundary' otherwise, 'none' when the organ has no tumor "
                   "(scripts/kg/build_predicted_corpus.py); on the retrieval-pool FLARE23 records the axis was never derived and reads 'none' on every "
                   "tumor-bearing entry, the no-finding value, so it can never agree with a single-organ record's 'contained' / 'boundary'"}
    pool = out["retrieval_pool_pre_dedup (corpora/corpus_flare23_kg.json, reference-derived)"]
    out["summary"] = (f"retrieval pool: containment 'none' on {pool.get('containment=none', 0)} of {pool['tumor_bearing_organ_entries']} tumor-bearing organ entries, "
                      f"sub-site 'unknown' on {pool.get('pancreas_subsite=unknown', 0)} of {sum(v for k, v in pool.items() if k.startswith('pancreas_subsite='))} pancreas entries; "
                      f"predicted 576-case corpus: {out['reasoning_suite_predicted (corpora/corpus_predicted_flare23.json)'].get('containment=boundary', 0)} 'boundary' / "
                      f"{out['reasoning_suite_predicted (corpora/corpus_predicted_flare23.json)'].get('containment=contained', 0)} 'contained' / "
                      f"{out['reasoning_suite_predicted (corpora/corpus_predicted_flare23.json)'].get('containment=none', 0)} 'none' on "
                      f"{out['reasoning_suite_predicted (corpora/corpus_predicted_flare23.json)']['tumor_bearing_organ_entries']} tumor-bearing entries")
    return out


def fmt_p(p):
    if p is None:
        return "---"
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    m = m.rstrip("0").rstrip(".")
    return f"${m}\\times10^{{{int(e)}}}$"


if __name__ == "__main__":
    main()
