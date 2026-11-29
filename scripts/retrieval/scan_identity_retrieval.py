#!/usr/bin/env python3
"""Scan-identity retrieval (CMPB revision, study lead's item 1, 2026-11-27).

A relevance standard that does not depend on the ranker's own axes: on the pool BEFORE de-duplication
(113 single-organ queries + the 1,312 FLARE23 KG records of corpora/corpus_flare23_kg.json), every query that
has a FLARE23 twin (the same scan re-shared; 112 of 113, results/audit/flare23_twin_census_complete_2026-10-03.json)
is run with that twin as the ONLY relevant candidate.  Reported per configuration (ii), (iii), (iii'), (iv):

  rank        1-based rank of the twin under the pipeline's ranking (stable sort on -score over the Table 5
              candidate order, i.e. exactly the order the published tables use);
  best/worst  the rank range the twin can take inside its tie: best = 1 + #(score > twin), worst = #(score >= twin);
  tie width   #(candidates whose score equals the twin's score), the twin included;
  MRR         mean reciprocal rank;  recall@10  fraction of queries whose twin is in the top 10.
  MRR / recall@10 are also given at the tie midpoint (rank = best + (width - 1) / 2), the expectation under a
  random tie-break, so the reader sees how much of the stable-sort number is tie order.

Two candidate sets: the full pre-dedup pool (1,424 candidates, the query itself excluded) and the FLARE23 records
only (1,312).  Two queries have two twins (case_00175, pancreas_107: both re-shares are in the corpus); the better
ranked twin is scored and the fact is recorded.  case_00146 has no twin and is not scored.

Scoring code is the shipped scorer (retrieval_core_local.similarity) under the Table 5 universe; nothing in the
existing tables is recomputed.  Stats as in the final rows: contrasts vs (ii) on per-query reciprocal rank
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
                    help="score with the finding-weighted variant (retrieval_core_variants, void fix off, as the delivered "
                         "item-1 run); outputs carry the suffix _finding_weighted")
    args = ap.parse_args()
    suffix = ""
    if args.finding_weighted:
        import retrieval_core_variants as V
        core.similarity = V.make_scorer(void_fix=False, finding_weighted=True)
        suffix = "_finding_weighted"
    os.makedirs(OUT_DIR, exist_ok=True)
    core.ORGAN_UNIVERSE = T.UNIVERSE
    pred = core.load_corpus("predicted", datasets=["kits", "lits", "msd"])
    gt = core.load_corpus("gt", datasets=["kits", "lits", "msd"])
    flare = {r["case_id"]: r for r in json.load(open(FLARE))["records"]}
    q113 = [i for i in pred if i in gt]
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
           "pool": {"n_queries_scored": len(twins), "query_without_twin": sorted(set(q113) - set(twins)),
                    "queries_with_two_twins": {k: v for k, v in twins.items() if len(v) > 1},
                    "n_flare23_records_pre_dedup": len(flare), "n_full_pool": len(q113) + len(flare),
                    "by_dataset": dict(collections.Counter(pred[q]["dataset"] for q in twins))},
           "candidate_sets": {}, "contrasts_vs_ii": {}, "per_query": {}}
    # Record-schema ceiling: the FLARE23 KG records carry containment = "none" and, for the pancreas, sub-site =
    # "unknown" on every tumor-bearing organ, while the single-organ predicted records carry containment and sub-site.
    # Two of the three (pancreas: four) scored axes therefore cannot agree between a query and its twin, so the twin's
    # score is capped at 2/3 (liver, kidney) or 1/2 (pancreas) and every FLARE23 record that shares the query's burden
    # and multiplicity ties with it.  Reported so the reader can separate the ranker from the record schema.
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
        "twin_score_ceiling": {"liver_kidney": "2/3 (containment cannot agree)", "pancreas": "1/2 (containment and sub-site cannot agree)"},
        "queries_twin_agrees_on_burden": sum(a["burden_cat"] for a in agree.values()),
        "queries_twin_agrees_on_multiplicity": sum(a["multiplicity"] for a in agree.values()),
        "queries_twin_agrees_on_both": sum(a["burden_cat"] and a["multiplicity"] for a in agree.values()),
        "queries_twin_at_ceiling": sum(a["burden_cat"] and a["multiplicity"] for a in agree.values()),
        "queries_twin_agrees_on_containment": sum(a["containment"] for a in agree.values()),
        "queries_twin_agrees_on_subsite": sum(a.get("anatomic_location", False) for a in agree.values()),
        "per_query_axis_agreement": agree}
    print("schema ceiling:", {k: v for k, v in out["record_schema_ceiling"].items() if k != "per_query_axis_agreement"})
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
