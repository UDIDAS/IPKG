#!/usr/bin/env python3
"""Retrieval with the two-lesion composites as candidates (CMPB revision, study lead's request of 2026-11-28).

Question.  The real corpora never exercise the false-penalty term of the coverage-blind scores: no pool member carries
a finding in an organ a single-organ query cannot observe.  The Set A composites of queries/query_suite_composites.py
do (a LiTS liver joined with a KiTS23 kidney observes {liver, kidney} with a lesion in each), so with them in the pool
a liver query meets candidates whose liver matches it and whose kidney it cannot see.  Under (ii) that kidney is
ignored; under (iii) it is a mismatch; under (iii') the query is imputed "no finding" there and disagrees.  The
finding-weighted score removes the observed-absent ties but keeps this term (the kidney carries a finding, w = 1), so
the question is whether ignoring observability still costs mAP under finding-weighting.

Pool.  The 1,311-case stress pool (113 single-organ predicted records of the corrected arm + 1,198 FLARE23 records,
retrieval_core_variants.corrected_predicted_113 / corpora/reissue_2026-10-03) plus Set A: every unordered pair of
single-organ cases from two different collections, joined as in query_suite_composites.join (union of the
observability sets and of the organ tables; system side from the predicted records, reference side from the P
reference records).  LiTS x KiTS23 756, LiTS x MSD 1,176, KiTS23 x MSD 2,016 = 3,948 composites.  For each query the
composites that contain the query's own case are left out, as the query itself is (a composite of the query and
another case is the query's own record plus one organ); the candidate counts are written to the JSON.  Relevance is
construction-defined exactly as in the stress test (Table 4): relevant() on the records the ranker sees, a
composite's record being the join of its sources' predicted records, so the rows on the 1,311 pool alone reproduce
Table 4's (ii), (iii), (iii') cells and the composites' effect is read against them.  (The P reference composites are
built too and written out for the record; they are not used for relevance.)  Candidate order = pool order (113,
FLARE23, composites), stable sort.

Scores.  Current (the corrected arm: void fix) and finding-weighted (void fix + finding weighting), configurations
(ii), (iii), (iii').  Per configuration: P@5, P@10, mAP, nDCG; dmAP vs (ii) within the score (paired query-level
bootstrap 95% CI, B = 5,000; sign-flip permutation p, B = 20,000, p = (k + 1) / (B + 1); seed 20261003; Holm step-down
within the score over its two contrasts); dmAP finding-weighted minus current per configuration (Holm over the three).
The same rows on the 1,311 pool without the composites are recomputed beside them, so the cost of the composites is
read off the same run.

Penalty term, measured directly.  For every (query, relevant composite) pair, S(query, the composite's same-organ
source record) - S(query, composite): the score the composite loses for the finding in the organ the query cannot
observe.  Zero under (ii) by construction; reported as median and mean per configuration and score.

-> results/retrieval/composites_candidates/composites_candidates_<date>.json, composites_candidates_rows_<date>.tex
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
DATE = os.environ.get("CC_DATE", datetime.date.today().isoformat())
OUT_DIR = os.path.join(ROOT, "results", "retrieval", "composites_candidates")
B_BOOT, B_PERM, SEED = 5000, 20000, 20261003
CFGS = {"(ii)": "proposed", "(iii)": "coverage_blind", "(iii')": "imputed_absent"}
LABEL = {"(ii)": "Predicted phenotypes, support-restricted (proposed)",
         "(iii)": "Predicted, coverage-blind (one-sided organs $=$ mismatch)",
         "(iii')": "Predicted, imputed absence (one-sided organs may agree)"}
VARIANT = os.environ.get("CC_VARIANT", "finding_weighted")      # or containment_void (study lead, 2026-12-01)
ARMS = {"current": dict(void_fix=True), VARIANT: dict(void_fix=True, **{VARIANT: True})}
SUFFIX = "" if VARIANT == "finding_weighted" else f"_{VARIANT}"
PAIRS = [("lits", "kits"), ("lits", "msd"), ("kits", "msd")]


def join(a, b):
    assert not (set(a["observed_organs"]) & set(b["observed_organs"]))
    return {"case_id": f"{a['case_id']}+{b['case_id']}", "dataset": "composite",
            "observed_organs": sorted(set(a["observed_organs"]) | set(b["observed_organs"])),
            "organs": {**a["organs"], **b["organs"]}}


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


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    core.ORGAN_UNIVERSE = T.UNIVERSE
    pred, q113, P, n_graft = V.corrected_predicted_113(ROOT)
    flare = {r["case_id"]: r for r in json.load(open(os.path.join(ROOT, "corpora", "reissue_2026-10-03", "corpus_flare23_kg_dedup_1311.json")))["records"]}
    fids = sorted(flare)
    by_ds = collections.defaultdict(list)
    for q in q113:
        by_ds[pred[q]["dataset"]].append(q)
    sys_c, ref_c, members, pair_of = {}, {}, {}, {}
    counts = {}
    for da, db in PAIRS:
        n = 0
        for a in by_ds[da]:
            for b in by_ds[db]:
                s, r = join(pred[a], pred[b]), join(P[a], P[b])
                sys_c[s["case_id"]] = s; ref_c[r["case_id"]] = r
                members[s["case_id"]] = (a, b); pair_of[s["case_id"]] = f"{da} x {db}"
                n += 1
        counts[f"{da} x {db}"] = n
    assert len(sys_c) == 3948, len(sys_c)
    cid_c = list(sys_c)
    sim_all = {**pred, **flare, **sys_c}
    rel_all = sim_all                                     # construction-defined relevance, as in the stress test
    base_cids = q113 + fids
    n_cands = {q: len(base_cids) - 1 + sum(1 for c in cid_c if q not in members[c]) for q in q113}
    n_rel_comp = {q: sum(1 for c in cid_c if q not in members[c] and core.relevant(rel_all[q], rel_all[c])) for q in q113}
    stress = json.load(open(os.path.join(ROOT, "results", "retrieval", "dedup", "retrieval_tables_1311_2026-10-07.json")))["tab:retrieval"]["corrected"]["rows"]
    print(f"pool 1,311 + {len(sys_c)} composites {counts}; candidates per query {min(n_cands.values())}-{max(n_cands.values())}; "
          f"relevant composites per query median {np.median(list(n_rel_comp.values())):g}")

    out = {"note": __doc__, "date": DATE, "seed": SEED, "B_boot": B_BOOT, "B_perm": B_PERM,
           "pool": {"n_queries": len(q113), "n_flare23": len(flare), "n_composites": len(sys_c), "composites_by_pair": counts,
                    "candidates_per_query": {"min": min(n_cands.values()), "max": max(n_cands.values()),
                                             "by_dataset": {ds: n_cands[qs[0]] for ds, qs in by_ds.items()}},
                    "relevant_composites_per_query_median": float(np.median(list(n_rel_comp.values()))),
                    "predicted_records": f"reissue_2026-10-01 with the P sub-site word on the predicted side ({n_graft} pancreas entries), the corrected arm"},
           "rows": {}, "rows_without_composites": {}, "ladder_within_score": {}, "variant": VARIANT, f"{VARIANT}_vs_current": {}, "penalty_term": {}}
    pq_store, pen_store = {}, {}
    for arm, sw in ARMS.items():
        core.similarity = V.make_scorer(**sw)
        out["rows"][arm], out["rows_without_composites"][arm] = {}, {}
        for cfg, mode in CFGS.items():
            pq = {}
            for q in q113:
                cids = [c for c in base_cids if c != q] + [c for c in cid_c if q not in members[c]]
                pq.update(T.per_query(sim_all, rel_all, [q], cids, mode))
            pq_store[(arm, cfg, "with")] = pq
            out["rows"][arm][cfg] = {"label": LABEL[cfg], **T.agg(pq)}
            pq0 = T.per_query(sim_all, rel_all, q113, base_cids, mode)
            pq_store[(arm, cfg, "without")] = pq0
            out["rows_without_composites"][arm][cfg] = {"label": LABEL[cfg], **T.agg(pq0)}
            if arm == "current":                          # the 1,311 rows ARE Table 4's corrected cells
                for k in ("n_queries", "P@5", "P@10", "mAP", "nDCG"):
                    assert abs(float(out["rows_without_composites"][arm][cfg][k]) - float(stress[cfg][k])) < 5e-4, (cfg, k)
                out["rows_without_composites"][arm][cfg]["reproduces_table5"] = True
            # penalty term over (query, relevant composite) pairs
            pen = []
            for q in q113:
                o = pred[q]["observed_organs"][0]
                for c in cid_c:
                    if q in members[c] or not core.relevant(rel_all[q], rel_all[c]):
                        continue
                    src = next(m for m in members[c] if pred[m]["observed_organs"][0] == o)
                    s_src, s_c = core.similarity(sim_all[q], sim_all[src], mode), core.similarity(sim_all[q], sim_all[c], mode)
                    if s_src is None or s_c is None:
                        continue
                    pen.append(s_src - s_c)
            pen = np.array(pen)
            pen_store[(arm, cfg)] = pen
            out["penalty_term"][f"{arm} {cfg}"] = {"n_pairs": int(len(pen)), "median": round(float(np.median(pen)), 4), "mean": round(float(pen.mean()), 4),
                                                   "share_positive": round(float(np.mean(pen > 1e-12)), 3)}
            print(f"{arm:17s} {cfg:6s} with composites mAP={out['rows'][arm][cfg]['mAP']:.3f} P@10={out['rows'][arm][cfg]['P@10']:.3f}  "
                  f"without mAP={out['rows_without_composites'][arm][cfg]['mAP']:.3f}  penalty median={np.median(pen):.3f} mean={pen.mean():.3f}")
    core.similarity = V.make_scorer(void_fix=True)
    rng = np.random.default_rng(SEED)
    for arm in ARMS:
        raw = {}
        for cfg in ("(iii)", "(iii')"):
            for which in ("with", "without"):
                c = paired(pq_store[(arm, cfg, which)], pq_store[(arm, "(ii)", which)], rng)
                key = f"{arm} {cfg} {which} composites"
                out["ladder_within_score"][key] = c
                if which == "with":
                    raw[key] = c["p_raw"]
        for key, ph in holm_stepdown(raw).items():
            out["ladder_within_score"][key]["p_holm_within_score"] = ph
        for key in list(out["ladder_within_score"]):
            if key.startswith(arm) and key.endswith("without composites"):
                out["ladder_within_score"][key]["p_holm_within_score"] = None
    raw = {}
    for cfg in CFGS:
        c = paired(pq_store[(VARIANT, cfg, "with")], pq_store[("current", cfg, "with")], rng)
        out[f"{VARIANT}_vs_current"][cfg] = c
        raw[cfg] = c["p_raw"]
    for key, ph in holm_stepdown(raw).items():
        out[f"{VARIANT}_vs_current"][key]["p_holm"] = ph
    out["families"] = {"ladder_within_score": "per score, the two comparator-vs-(ii) dmAP contrasts with the composites in the pool, one step-down Holm; the "
                                              "without-composites contrasts are the stress-test rows recomputed and carry raw p only",
                       f"{VARIANT}_vs_current": "three dmAP contrasts (one per configuration, composites in the pool), one step-down Holm"}
    jp = os.path.join(OUT_DIR, f"composites_candidates{SUFFIX}_{DATE}.json")
    json.dump(out, open(jp, "w"), indent=1)

    tex = [f"% Retrieval with the Set A composites as candidates (1,311 pool + 3,948 two-lesion composites, own-case composites excluded per query), {DATE},",
           "% scripts/retrieval/composites_as_candidates.py. Columns: configuration & P@10 & mAP & nDCG & dmAP vs (ii) [95% CI] & p (Holm within score) &",
           "% mAP on the 1,311 pool alone & penalty term median (mean): S(query, same-organ source) - S(query, composite) over relevant composites"]
    for arm, title in (("current", "Current score (corrected arm)"), (VARIANT, VARIANT.replace("_", "-").capitalize() + " score")):
        tex.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for cfg in CFGS:
            r, r0 = out["rows"][arm][cfg], out["rows_without_composites"][arm][cfg]
            c = out["ladder_within_score"].get(f"{arm} {cfg} with composites")
            dcol = "--- & ---" if c is None else f"${c['delta']:+.3f}$ [${c['ci95'][0]:+.3f}$, ${c['ci95'][1]:+.3f}$] & {fp(c['p_holm_within_score'])}"
            pen = out["penalty_term"][f"{arm} {cfg}"]
            tex.append(f" {cfg:7s} & {r['P@10']:.3f} & {r['mAP']:.3f} & {r['nDCG']:.3f} & {dcol} & {r0['mAP']:.3f} & {pen['median']:.3f} ({pen['mean']:.3f}) \\\\")
    tex.append("\\multicolumn{8}{l}{\\emph{Finding-weighted $-$ current, composites in the pool}} \\\\")
    for cfg, c in out[f"{VARIANT}_vs_current"].items():
        tex.append(f" {cfg:7s} & \\multicolumn{{3}}{{l}}{{}} & ${c['delta']:+.3f}$ [${c['ci95'][0]:+.3f}$, ${c['ci95'][1]:+.3f}$] & {fp(c['p_holm'])} & & \\\\")
    tp = os.path.join(OUT_DIR, f"composites_candidates_rows{SUFFIX}_{DATE}.tex")
    open(tp, "w").write("\n".join(tex) + "\n")
    print("\nladder within score:")
    for k, c in out["ladder_within_score"].items():
        print(f"  {k:40s} dmAP {c['delta']:+.3f} {c['ci95']} p_raw={c['p_raw']:.2g} Holm={c.get('p_holm_within_score')}")
    print(f"{VARIANT} vs current:")
    for k, c in out[f"{VARIANT}_vs_current"].items():
        print(f"  {k:8s} dmAP {c['delta']:+.3f} {c['ci95']} p_raw={c['p_raw']:.2g} Holm={c['p_holm']}")
    print(f"-> {jp}\n-> {tp}")


if __name__ == "__main__":
    main()
