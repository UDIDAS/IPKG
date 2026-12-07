#!/usr/bin/env python3
"""What configuration (iii') imputed absence returns, on the records the tables use (study lead, 2026-12-06).

Scorer = the corrected arm of the tables: retrieval_core_variants.make_scorer(void_fix=True), mode "imputed_absent".
Organs compared = observed(Q) | observed(C); an organ observed on one side only is compared against the imputed
record {burden none, multiplicity none, containment none, sub-site na}; an organ observed by neither is skipped
(not in the sum, not in the denominator).

Asserted:
  (a) one-sided organ with no lesion          -> per-organ agreement 1 (every organ; pancreas sub-site void dropped)
  (b) one-sided organ with a lesion, derived  -> 0  (KiTS / LiTS / MSD records: containment boundary or contained)
      one-sided organ with a lesion, FLARE23  -> 1/3: FLARE23 pool records carry containment "none" (never derived,
      scripts/retrieval/build_flare23_corpus.py), which agrees with the imputed "none".  With containment_void=True
      (the containment-void sensitivity arm) that axis is dropped and the agreement is 0.
  (c) organ observed by neither               -> not counted
  Test pair: every liver-only LiTS query x every four-organ FLARE23 stress-pool candidate with no lesion anywhere
  scores exactly 3/4.  (The pre-void-fix scorer, retrieval_core_local.similarity, gives 11/16: the lesion-free
  pancreas sub-site "unknown" vs the imputed "na" counts as a mismatch there.)

  python scripts/audit/check_iii_prime_semantics.py
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "retrieval"))
import retrieval_core_local as core                       # noqa: E402
import retrieval_core_variants as V                       # noqa: E402
import retrieval_tables_789 as T                          # noqa: E402

core.ORGAN_UNIVERSE = T.UNIVERSE
S = V.make_scorer(void_fix=True)
S_cv = V.make_scorer(void_fix=True, containment_void=True)
pred = core.load_corpus("predicted", datasets=["kits", "lits", "msd"])
pool = json.load(open(os.path.join(ROOT, "corpora", "reissue_2026-10-03", "corpus_flare23_kg_dedup_1311.json")))["records"]


def rec(organs):
    return {"observed_organs": sorted(organs), "organs": organs}


def one_sided(p, organ, scorer):
    """Per-organ agreement of `organ` observed only on the candidate, read off a pair whose other organ is identical."""
    anchor, ds = ("kidney", "kits") if organ == "liver" else ("liver", "lits")
    a = next(r for r in pred.values() if r["dataset"] == ds)["organs"][anchor]
    s = scorer(rec({anchor: a}), rec({anchor: a, organ: p}), "imputed_absent")
    return round(2 * s - 1, 6)


def first(records, organ, tumor):
    return next(r["organs"][organ] for r in records if organ in r["organs"] and bool(r["organs"][organ].get("has_tumor")) == tumor)


out = {}
for o in ("liver", "kidney", "pancreas", "spleen"):
    out[f"(a) {o}, no lesion"] = one_sided(first(pool, o, False), o, S)
    assert out[f"(a) {o}, no lesion"] == 1.0
for o in ("liver", "kidney", "pancreas"):
    out[f"(b) {o}, lesion, FLARE23 pool"] = one_sided(first(pool, o, True), o, S)
    assert abs(out[f"(b) {o}, lesion, FLARE23 pool"] - 1 / 3) < 1e-6
    out[f"(b) {o}, lesion, FLARE23 pool, containment_void"] = one_sided(first(pool, o, True), o, S_cv)
    assert out[f"(b) {o}, lesion, FLARE23 pool, containment_void"] == 0.0
for o in ("kidney", "pancreas"):
    out[f"(b) {o}, lesion, derived record"] = one_sided(first(pred.values(), o, True), o, S)
    assert out[f"(b) {o}, lesion, derived record"] == 0.0
liver = next(r for r in pred.values() if r["dataset"] == "lits")["organs"]["liver"]
out["(c) organ observed by neither"] = S(rec({"liver": liver}), rec({"liver": liver}), "imputed_absent")
assert out["(c) organ observed by neither"] == 1.0

lits = [r for r in pred.values() if r["dataset"] == "lits"]
clean = [r for r in pool if set(r["observed_organs"]) == {"liver", "kidney", "pancreas", "spleen"}
         and not any(p.get("has_tumor") for p in r["organs"].values())]
scores = {S(q, c, "imputed_absent") for q in lits for c in clean}
assert scores == {0.75}, scores
out["test: LiTS liver-only x lesion-free four-organ FLARE23"] = {"pairs": len(lits) * len(clean), "scores": sorted(scores)}
out["same pairs, pre-void-fix scorer"] = sorted({core.similarity(q, c, "imputed_absent") for q in lits for c in clean})
for k, v in out.items():
    print(f"{k}: {v}")
print("all assertions hold")
