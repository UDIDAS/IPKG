#!/usr/bin/env python3
"""Finding-weighted score: the primary benchmark, the stress test and the stratified table re-run with the variant
(CMPB revision, study lead's item 3, 2026-11-27).  Item 1 (scan identity) is re-run by
`scan_identity_retrieval.py --finding-weighted`.

Variant (retrieval_core_variants.similarity_v, finding_weighted=True): each compared organ carries weight 1 if a
finding is recorded on either side and 0 if both sides record no finding; S is the weighted mean of the per-organ
agreements, and S = 0 when the two records agree only on absence.  The manuscript's future-work sentence:
"weighting per-organ agreement by the presence of a finding would remove the uninformative observed-absent ties at
S = 1".

Baseline = the corrected arm of the manuscript's tables, reproduced here from the public files: system records =
corpora/reissue_2026-10-01 predicted records with the P sub-site word on the predicted side
(retrieval_core_variants.corrected_predicted_113: the per-case overlay the corrected arm applies to both sides),
reference records = results/retrieval/inputs/reference_records_published_corrected_113.json (P), void fix on, stress
pool = the 113 + corpora/reissue_2026-10-03/corpus_flare23_kg_dedup_1311.json (1,198; 1,311 cases), Table 4 (stress test)
universe, candidate order = pool order with a stable sort (retrieval_tables_789).  Every exported corrected row of the
primary benchmark, the stress test and the three strata reproduces cell for cell (P@5, P@10, mAP, nDCG, spurious@10,
mismatch@10, n); the script asserts it and the status is written to the JSON.  (The 2026-11-28 first run used the
re-issue's own "unknown" sub-site on the predicted side and differed on the (iii), (iii') and stress (iv) rows; that
was the vocabulary, not the tie order.)

Blocks: primary (113 queries, relevance = the corrected labels, which equal relevant() on the P reference records),
stress (113 queries vs the 1,311 pool, construction-defined relevance), strata (a) within-dataset, (b) single-organ
-> FLARE23, (c) FLARE23 -> single-organ.  Configurations (i)-(iv) where the table has them.

Tie statistics per query: top tie width (candidates at the maximal score), number of distinct score levels, and
whether the rank-10 cut falls inside a tie group (the top-10 is then decided by candidate order).  Reported as
medians / shares per configuration, baseline and variant.

Statistics: variant - baseline paired ΔmAP per configuration (query-level bootstrap 95% CI, B = 5,000; sign-flip
permutation p, B = 20,000, p = (k+1)/(B+1); seed 20261003), one step-down Holm over the family FV of all
variant-vs-baseline contrasts; and, under the variant, the comparator-vs-(ii) contrasts of each table with Holm
within the block (as the tables do), so the reader sees whether the ladder holds.

-> results/retrieval/finding_weighted/finding_weighted_<date>.json, finding_weighted_rows_<date>.tex
"""
import collections
import datetime
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE)
import retrieval_core_local as core                       # noqa: E402
import retrieval_tables_789 as T                          # noqa: E402
import retrieval_core_variants as V                       # noqa: E402

ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
INP = os.path.join(ROOT, "results", "retrieval", "inputs")
DATE = os.environ.get("FW_DATE", datetime.date.today().isoformat())
VARIANT = "containment_void" if "--variant=containment_void" in sys.argv or "containment_void" in sys.argv else "finding_weighted"
# --variant containment_void (study lead, 2026-12-01): the same blocks with retrieval_core_variants.containment_void=True
# as the variant arm; outputs under results/retrieval/containment_void/containment_void_<date>.json and the scan-identity
# variant file scan_identity_containment_void_<date>.json (scan_identity_retrieval.py --containment-void).
OUT_DIR = os.path.join(ROOT, "results", "retrieval", VARIANT)
B_BOOT, B_PERM, SEED = 5000, 20000, 20261003
MODES = {"(i)": "proposed", "(ii)": "proposed", "(iii)": "coverage_blind", "(iii')": "imputed_absent", "(iv)": "base"}
LABEL = {"(i)": "Reference phenotypes, support-restricted (upper bound)",
         "(ii)": "Predicted phenotypes, support-restricted (proposed)",
         "(iii)": "Predicted, coverage-blind (one-sided organs $=$ mismatch)",
         "(iii')": "Predicted, imputed absence (one-sided organs may agree)",
         "(iv)": "Predicted, organ-agnostic baseline"}


def tie_stats(sim, qids, cids, mode):
    """Per query: top tie width, distinct levels, rank-10 cut inside a tie."""
    out = {}
    for qi in qids:
        sc = []
        for bi in cids:
            if bi == qi:
                continue
            s = core.similarity(sim[qi], sim[bi], mode)
            if s is not None:
                sc.append(round(s, 9))
        if not sc:
            continue
        sc.sort(reverse=True)
        top = sum(1 for s in sc if s == sc[0])
        levels = len(set(sc))
        cut_in_tie = len(sc) > 10 and sc[9] == sc[10]
        out[qi] = {"top_tie_width": top, "levels": levels, "cut10_in_tie": bool(cut_in_tie), "n_cands": len(sc)}
    return out


def tie_summary(ts):
    w = np.array([v["top_tie_width"] for v in ts.values()], float)
    lv = np.array([v["levels"] for v in ts.values()], float)
    q = lambda a, p: float(np.percentile(a, p, method="nearest"))
    return {"n": len(ts), "top_tie_width_median": float(np.median(w)), "top_tie_width_IQR": [q(w, 25), q(w, 75)],
            "top_tie_width_mean": round(float(w.mean()), 1),
            "levels_median": float(np.median(lv)), "cut10_in_tie_share": round(float(np.mean([v["cut10_in_tie"] for v in ts.values()])), 3)}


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


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    core.ORGAN_UNIVERSE = T.UNIVERSE
    pred, q113, P, n_graft = V.corrected_predicted_113(ROOT)
    L = json.load(open(os.path.join(INP, "relevance_labels_published_corrected_113.json")))
    assert set(q113) == set(pred) == set(P)
    print(f"predicted records: re-issue 2026-10-01 with the P sub-site word grafted on {n_graft} pancreas entries")
    # gate: the corrected labels equal relevant() on the P reference records
    for qi in q113:
        for bi in q113:
            if bi != qi:
                assert L["relevance"]["P"][qi][bi] == (1 if core.relevant(P[qi], P[bi]) else 0), (qi, bi)
    flare = {r["case_id"]: r for r in json.load(open(os.path.join(ROOT, "corpora", "reissue_2026-10-03", "corpus_flare23_kg_dedup_1311.json")))["records"]}
    fids = sorted(flare)
    pool = {**pred, **flare}
    cids = q113 + fids
    exp_primary = json.load(open(os.path.join(INP, "graph_rows_perquery_published_corrected_2026-10-05.json")))["corrected"]["rows"]
    t1311 = json.load(open(os.path.join(ROOT, "results", "retrieval", "dedup", "retrieval_tables_1311_2026-10-07.json")))
    exp_stress = t1311["tab:retrieval"]["corrected"]["rows"]
    exp_strata = t1311["tab:retrieval-strata"]["corrected"]

    arms = {"baseline": V.make_scorer(void_fix=True),
            "variant": V.make_scorer(void_fix=True, **{VARIANT: True})}
    out = {"note": __doc__, "variant": VARIANT, "date": DATE, "seed": SEED, "B_boot": B_BOOT, "B_perm": B_PERM,
           "pool": {"n_queries": len(q113), "n_flare23": len(flare), "n_pool": len(cids), "predicted_records": "reissue_2026-10-01 + P sub-site on the predicted side", "n_subsite_grafted": n_graft},
           "blocks": {}, "reproduction": {}, "contrasts_variant_vs_baseline": {}, "ladder_under_variant": {}}
    rng = np.random.default_rng(SEED)
    pq_store = {}

    def block(name, specs, exp, exp_key=lambda cfg: cfg):
        """specs: cfg -> (sim, rel, qids, cids, mode, multi)."""
        res = {}
        for arm, scorer in arms.items():
            core.similarity = scorer
            res[arm] = {}
            for cfg, (sim, rel, qids, cc, mode, multi) in specs.items():
                pq = T.per_query(sim, rel, qids, cc, mode, multi_organ_queries=multi)
                pq_store[(name, arm, cfg)] = pq
                a = T.agg(pq)
                ts = tie_summary(tie_stats(sim, [q for q in qids if q in pq], cc, mode))   # scored queries only
                res[arm][cfg] = {"label": LABEL.get(cfg, cfg), **a, "ties": ts}
        core.similarity = V.make_scorer(void_fix=True)      # leave the module in the baseline state
        out["blocks"][name] = res
        # reproduction of the exported corrected rows (baseline arm)
        rep = {}
        for cfg in specs:
            e = exp.get(exp_key(cfg)) if exp else None
            if not e:
                continue
            mine = res["baseline"][cfg]
            keys = [k for k in ("n_queries", "P@5", "P@10", "mAP", "nDCG", "spurious@10", "mismatch@10") if k in e and e[k] is not None]
            same = all(abs(float(mine[k]) - float(e[k])) < 5e-4 for k in keys if mine.get(k) is not None)
            rep[cfg] = {"exact": same, "mine_mAP": mine["mAP"], "exported_mAP": e["mAP"]}
        out["reproduction"][name] = rep
        for cfg, r in rep.items():
            assert r["exact"], (name, cfg, r)                  # the baseline IS the exported corrected arm
        for cfg in specs:
            print(f"{name:8s} {cfg:6s} baseline mAP={res['baseline'][cfg]['mAP']}  variant mAP={res['variant'][cfg]['mAP']}  "
                  f"top-tie median {res['baseline'][cfg]['ties']['top_tie_width_median']:.0f} -> {res['variant'][cfg]['ties']['top_tie_width_median']:.0f}  "
                  f"cut10-in-tie {res['baseline'][cfg]['ties']['cut10_in_tie_share']} -> {res['variant'][cfg]['ties']['cut10_in_tie_share']}"
                  + (f"  [exported {rep[cfg]['exported_mAP']}{'' if rep[cfg]['exact'] else ' NOT exact'}]" if cfg in rep else ""))
        return res

    # ---- primary: ranks on predicted (reissue) / P reference for (i); relevance = relevant() on P (== corrected labels)
    block("primary", {"(i)": (P, P, q113, q113, "proposed", False),
                      "(ii)": (pred, P, q113, q113, "proposed", False),
                      "(iii)": (pred, P, q113, q113, "coverage_blind", False),
                      "(iii')": (pred, P, q113, q113, "imputed_absent", False),
                      "(iv)": (pred, P, q113, q113, "base", False)}, exp_primary)
    # ---- stress: 1,311 pool, construction-defined relevance (own records)
    block("stress", {"(ii)": (pool, pool, q113, cids, "proposed", False),
                     "(iii)": (pool, pool, q113, cids, "coverage_blind", False),
                     "(iii')": (pool, pool, q113, cids, "imputed_absent", False),
                     "(iv)": (pool, pool, q113, cids, "base", False)}, exp_stress)
    # ---- strata
    sa = {}
    for cfg, mode in (("(ii)", "proposed"), ("(iii)", "coverage_blind"), ("(iii')", "imputed_absent")):
        sa[cfg] = (pred, pred, q113, q113, mode, False)       # (a) pooled within-dataset: candidates of the same dataset only
    # within-dataset pooling as in retrieval_tables_789: per dataset candidate sets, pooled per-query metrics
    res_a = {}
    for arm, scorer in arms.items():
        core.similarity = scorer
        res_a[arm] = {}
        for cfg, mode in (("(ii)", "proposed"), ("(iii)", "coverage_blind"), ("(iii')", "imputed_absent")):
            pq = {}
            tsall = {}
            for ds in ("kits", "lits", "msd"):
                dsq = [i for i in q113 if pred[i]["dataset"] == ds]
                pq_ds = T.per_query(pred, pred, dsq, dsq, mode)
                pq.update(pq_ds)
                tsall.update(tie_stats(pred, [q for q in dsq if q in pq_ds], dsq, mode))
            pq_store[("strata_a", arm, cfg)] = pq
            res_a[arm][cfg] = {"label": LABEL[cfg], **T.agg(pq), "ties": tie_summary(tsall)}
    core.similarity = V.make_scorer(void_fix=True)
    out["blocks"]["strata_a"] = res_a
    ea = exp_strata["(a) within-dataset control"]["pooled"]
    out["reproduction"]["strata_a"] = {cfg: {"exact": abs(res_a["baseline"][cfg]["mAP"] - ea[m]["mAP"]) < 5e-4, "mine_mAP": res_a["baseline"][cfg]["mAP"], "exported_mAP": ea[m]["mAP"]}
                                       for cfg, m in (("(ii)", "proposed"), ("(iii)", "coverage_blind"), ("(iii')", "imputed_absent"))}
    assert all(r["exact"] for r in out["reproduction"]["strata_a"].values()), out["reproduction"]["strata_a"]
    for cfg in res_a["baseline"]:
        print(f"strata_a {cfg:6s} baseline mAP={res_a['baseline'][cfg]['mAP']}  variant mAP={res_a['variant'][cfg]['mAP']}  [exported {out['reproduction']['strata_a'][cfg]['exported_mAP']}]")
    block("strata_b", {"(ii)": (pool, pool, q113, fids, "proposed", False),
                       "(iii)": (pool, pool, q113, fids, "coverage_blind", False),
                       "(iii')": (pool, pool, q113, fids, "imputed_absent", False)},
          {k: exp_strata["(b) single-organ -> FLARE23"]["rows"][m] for k, m in (("(ii)", "proposed"), ("(iii)", "coverage_blind"), ("(iii')", "imputed_absent"))})
    block("strata_c", {"(ii)": (pool, pool, fids, q113, "proposed", True),
                       "(iii)": (pool, pool, fids, q113, "coverage_blind", True),
                       "(iii')": (pool, pool, fids, q113, "imputed_absent", True)},
          {k: exp_strata["(c) FLARE23 -> single-organ"]["rows"][m] for k, m in (("(ii)", "proposed"), ("(iii)", "coverage_blind"), ("(iii')", "imputed_absent"))})

    # ---- contrasts: variant vs baseline, family FV
    raw = {}
    for (name, arm, cfg), pq in list(pq_store.items()):
        if arm != "variant":
            continue
        key = f"{name} {cfg}"
        c = paired(pq, pq_store[(name, "baseline", cfg)], rng)
        out["contrasts_variant_vs_baseline"][key] = c
        raw[key] = c["p_raw"]
    for key, ph in holm_stepdown(raw).items():
        out["contrasts_variant_vs_baseline"][key]["p_holm_FV"] = ph
    out["family_FV"] = f"{len(raw)} variant-vs-baseline dmAP contrasts (every block x configuration), one step-down Holm"
    # ---- ladder under the variant: comparators vs (ii), Holm within block
    for name in ("primary", "stress", "strata_b", "strata_c"):
        cfgs = [c for (n, a, c) in pq_store if n == name and a == "variant" and c != "(ii)"]
        raw_b = {}
        for cfg in cfgs:
            c = paired(pq_store[(name, "variant", cfg)], pq_store[(name, "variant", "(ii)")], rng)
            out["ladder_under_variant"][f"{name} {cfg}"] = c
            raw_b[f"{name} {cfg}"] = c["p_raw"]
        for key, ph in holm_stepdown(raw_b).items():
            out["ladder_under_variant"][key]["p_holm_block"] = ph
    # identity checks in (a)
    out["strata_a_identity_under_variant"] = {cfg: all(abs(pq_store[("strata_a", "variant", cfg)][q]["ap"] - pq_store[("strata_a", "variant", "(ii)")][q]["ap"]) < 1e-12
                                                       for q in pq_store[("strata_a", "variant", "(ii)")]) for cfg in ("(iii)", "(iii')")}

    # ---- item 1 under the variant (scan_identity_retrieval.py, run twice: plain and --finding-weighted)
    si_dir = os.path.join(ROOT, "results", "retrieval", "scan_identity")
    si = {}
    import glob
    base_si = sorted(f for f in glob.glob(os.path.join(si_dir, "scan_identity_????-??-??.json")))      # latest baseline run
    si_files = {"baseline": os.path.basename(base_si[-1]) if base_si else f"scan_identity_{DATE}.json",
                "variant": f"scan_identity_{VARIANT}_{DATE}.json"}
    for arm, fn in si_files.items():
        fp_ = os.path.join(si_dir, fn)
        if os.path.exists(fp_):
            si[arm] = json.load(open(fp_))
    if len(si) == 2:
        out["scan_identity"] = {"source": {a: os.path.relpath(os.path.join(si_dir, f), ROOT) for a, f in si_files.items()},
                                "rows": {}}
        rng_si = np.random.default_rng(SEED)
        raw_si = {}
        for cs in ("full_pool", "flare23_only"):
            for cfg in ("(ii)", "(iii)", "(iii')", "(iv)"):
                b, v = si["baseline"]["candidate_sets"][cs][cfg], si["variant"]["candidate_sets"][cs][cfg]
                pb = {q: {"rr": 1 / x["rank"]} for q, x in si["baseline"]["per_query"][f"{cs} {cfg}"].items() if x["rank"] is not None}
                pv = {q: {"rr": 1 / x["rank"]} for q, x in si["variant"]["per_query"][f"{cs} {cfg}"].items() if x["rank"] is not None}
                c = paired(pv, pb, rng_si, key="rr")
                key = f"{cs} {cfg}"
                out["scan_identity"]["rows"][key] = {"MRR_baseline": b["MRR"], "MRR_variant": v["MRR"],
                                                     "recall10_baseline": b["recall@10"], "recall10_variant": v["recall@10"],
                                                     "tie_width_median_baseline": b["tie_width_median"], "tie_width_median_variant": v["tie_width_median"],
                                                     "rank_median_baseline": b["rank_median"], "rank_median_variant": v["rank_median"], "dMRR": c}
                raw_si[key] = c["p_raw"]
        for key, ph in holm_stepdown(raw_si).items():
            out["scan_identity"]["rows"][key]["dMRR"]["p_holm_FS"] = ph
        out["scan_identity"]["family_FS"] = f"{len(raw_si)} variant-vs-baseline dMRR contrasts, one step-down Holm"
        for key, r in out["scan_identity"]["rows"].items():
            print(f"scan-id {key:20s} MRR {r['MRR_baseline']:.3f} -> {r['MRR_variant']:.3f}  tie width median {r['tie_width_median_baseline']:g} -> {r['tie_width_median_variant']:g}  "
                  f"dMRR {r['dMRR']['delta']:+.3f} {r['dMRR']['ci95']} Holm={r['dMRR']['p_holm_FS']}")

    jp = os.path.join(OUT_DIR, f"{VARIANT}_{DATE}.json")
    json.dump(out, open(jp, "w"), indent=1)

    # ---- LaTeX rows: block, cfg, baseline mAP, variant mAP, dmAP [CI], p (Holm FV), top tie width median b -> v, cut10 share b -> v
    def fp(p):
        if p >= 0.001:
            return f"{p:.3f}"
        m, e = f"{p:.1e}".split("e")
        return f"${m.rstrip('0').rstrip('.')}\\times10^{{{int(e)}}}$"
    tex = [f"% {VARIANT.replace('_', '-')} score vs the corrected-arm baseline, both computed by scripts/retrieval/finding_weighted_rerun.py --variant {VARIANT}, {DATE}.",
           "% Columns: configuration & baseline mAP & variant mAP & dmAP [95% CI] & p (Holm, FV) & top tie width median (baseline -> variant) & share of queries with the rank-10 cut inside a tie (baseline -> variant)"]
    titles = {"primary": "Primary benchmark (113 queries)", "stress": "Stress test (1,311-case pool)", "strata_a": "(a) within-dataset control",
              "strata_b": "(b) single-organ $\\rightarrow$ FLARE23", "strata_c": "(c) FLARE23 $\\rightarrow$ single-organ"}
    for name in ("primary", "stress", "strata_a", "strata_b", "strata_c"):
        tex.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{titles[name]}}}}} \\\\")
        for cfg, b in out["blocks"][name]["baseline"].items():
            v = out["blocks"][name]["variant"][cfg]
            c = out["contrasts_variant_vs_baseline"][f"{name} {cfg}"]
            tex.append(f" {cfg:7s} & {b['mAP']:.3f} & {v['mAP']:.3f} & ${c['delta']:+.3f}$ [${c['ci95'][0]:+.3f}$, ${c['ci95'][1]:+.3f}$] & {fp(c['p_holm_FV'])} & "
                       f"{b['ties']['top_tie_width_median']:g} $\\rightarrow$ {v['ties']['top_tie_width_median']:g} & "
                       f"{b['ties']['cut10_in_tie_share']:.2f} $\\rightarrow$ {v['ties']['cut10_in_tie_share']:.2f} \\\\")
    if "scan_identity" in out:
        tex.append("\\multicolumn{7}{l}{\\emph{Scan identity (item 1): MRR, twin tie width}} \\\\")
        for key, r in out["scan_identity"]["rows"].items():
            c = r["dMRR"]
            tex.append(f" {key} & {r['MRR_baseline']:.3f} & {r['MRR_variant']:.3f} & ${c['delta']:+.3f}$ [${c['ci95'][0]:+.3f}$, ${c['ci95'][1]:+.3f}$] & {fp(c['p_holm_FS'])} & "
                       f"{r['tie_width_median_baseline']:g} $\\rightarrow$ {r['tie_width_median_variant']:g} & --- \\\\")
    tp = os.path.join(OUT_DIR, f"{VARIANT}_rows_{DATE}.tex")
    open(tp, "w").write("\n".join(tex) + "\n")
    print("\nvariant vs baseline:")
    for k, c in out["contrasts_variant_vs_baseline"].items():
        print(f"  {k:18s} dmAP {c['delta']:+.3f} {c['ci95']} p_raw={c['p_raw']:.2g} Holm={c['p_holm_FV']}")
    print(f"-> {jp}\n-> {tp}")


if __name__ == "__main__":
    main()
