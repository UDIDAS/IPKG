#!/usr/bin/env python3
"""Scorer variants on top of retrieval_core_local (CMPB revision, 2026-11-28).

similarity_v(A, B, mode, void_fix=False, finding_weighted=False) is retrieval_core_local.similarity with two switches.
With both off it is the shipped scorer, checked pair for pair by `assert_identity()`.

  void_fix (V1, the co-author's corrected arm, shipped in the application): the pancreatic sub-site axis
      (anatomic_location, the only LOC_CAT) is dropped from an organ's mean, numerator and denominator, whenever either
      side is void ("na", "unknown", "none"); an organ left with no comparable axis contributes nothing to the record
      mean. The delivered scorer instead returns 1.0 for two voids spelled the same way and 0.0 otherwise.

  finding_weighted (the future-work variant of the manuscript: "weighting per-organ agreement by the presence of a
      finding would remove the uninformative observed-absent ties at S = 1"): each compared organ carries weight
      w_o = 1 if a finding (has_tumor) is recorded on either side, 0 if both sides record no finding. S is the
      w-weighted mean of the per-organ agreements; when no compared organ carries a finding (the two records agree
      only on absence) S = 0. Two observed-absent organs therefore no longer tie at S = 1 with a pair that agrees on a
      finding. An organ observed on one side only keeps the mode's own rule: under (iii) coverage-blind it is a
      mismatch (a = 0) and counts when the observed side records a finding, under (iii') the imputed "no finding"
      record is compared like an observed-absent one (w = 0 against an observed-absent organ, w = 1 and a = 0 against
      a finding). Under (iv) the single compared organ is scored the same way.
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import retrieval_core_local as core                       # noqa: E402

VOID = ("na", "unknown", "none")
IMPUTED = {"burden_cat": "none", "multiplicity": "none", "containment": "none", "anatomic_location": "na", "has_tumor": False}


def organ_agreement(pa, pb, cats, graded, void_fix, weights=None):
    """Mean feature agreement over cats; None if no axis is comparable (void_fix only)."""
    w = weights if weights is not None else {c: 1.0 for c in core.CATS}
    num = den = 0.0
    for c in cats:
        if void_fix and c in core.LOC_CATS and (pa.get(c, "none") in VOID or pb.get(c, "none") in VOID):
            continue
        num += w.get(c, 1.0) * core.feat_agree(pa, pb, c, graded)
        den += w.get(c, 1.0)
    if den == 0:
        return None
    return num / den


def has_finding(p):
    return bool(p.get("has_tumor"))


def similarity_v(A, B, mode, void_fix=False, finding_weighted=False, weights=None, gamma_min=1):
    oa, ob = set(A["observed_organs"]), set(B["observed_organs"])
    if mode == "base":
        o_a, o_b = sorted(oa)[0], sorted(ob)[0]
        fa, fb = core.phen(A, o_a), core.phen(B, o_b)
        a = float(np.mean([1.0 if fa.get(c, "none") == fb.get(c, "none") else 0.0 for c in core.CATS[:3]]))
        if finding_weighted and not (has_finding(fa) or has_finding(fb)):
            return 0.0
        return a
    if mode == "proposed":
        shared = oa & ob
        if len(shared) < gamma_min:
            return None
        organs, graded = shared, True
    elif mode == "coverage_blind":
        organs, graded = set(core.ORGAN_UNIVERSE), True
    elif mode == "imputed_absent":
        organs, graded = oa | ob, True
    elif mode == "graded":
        organs, graded = oa | ob, True
    elif mode in ("typed", "flat_tier"):
        organs, graded = oa | ob, False
    else:
        raise ValueError(mode)

    sims, wts = [], []
    for o in sorted(organs):
        pa, pb = core.phen(A, o), core.phen(B, o)
        if pa is None and pb is None:
            continue
        cats = core.organ_cats(o)
        if pa is None or pb is None:
            if mode == "coverage_blind":
                present = pa if pa is not None else pb
                sims.append(0.0)
                wts.append(1.0 if (not finding_weighted or has_finding(present)) else 0.0)
            elif mode == "imputed_absent":
                pa2, pb2 = (IMPUTED if pa is None else pa), (IMPUTED if pb is None else pb)
                a = organ_agreement(pa2, pb2, cats, graded, void_fix, weights)
                if a is None:
                    continue
                sims.append(a)
                wts.append(1.0 if (not finding_weighted or has_finding(pa2) or has_finding(pb2)) else 0.0)
            continue
        a = organ_agreement(pa, pb, cats, graded, void_fix, weights)
        if a is None:
            continue
        sims.append(a)
        wts.append(1.0 if (not finding_weighted or has_finding(pa) or has_finding(pb)) else 0.0)
    if not sims:
        return None if mode == "proposed" else 0.0
    if finding_weighted:
        if sum(wts) == 0:
            return 0.0                                    # agreement on absence only: uninformative
        return float(np.average(sims, weights=wts))
    return float(np.average(sims, weights=wts))


def corrected_predicted_113(root):
    """The 113 predicted records of the manuscript's corrected arm (P vocabulary on the PREDICTED side).

    The exported corrected rows were computed by the co-author's build (ipkg-v2/build_retrieval_tables.py, arm
    "corrected" = P + V1) with ipkg_scorer_fixed.resolve_record() applied to BOTH sides of every pair.  That module is
    not in this repository, but its effect on the predicted side is fully determined by the public files: the sub-site
    overlay is a per-case word applied to the predicted and the reference record of a case alike (Supplementary
    Appendix, "the corrected sub-site itself is a per-case overlay applied to both the predicted and the reference
    record of a case"), so the predicted record takes its pancreas sub-site from the P reference record of the same
    case.  Every other field is the 2026-10-01 re-issue as shipped.  With these records and the void fix, every row of
    the exported corrected primary benchmark, stress test and strata reproduces cell for cell (asserted by
    finding_weighted_rerun.py); with the re-issue's own "unknown" sub-site on the predicted side the primary (iii),
    (iii') and stress (iii), (iii'), (iv) rows differ (0.934 vs 0.961, 0.917 vs 0.928, 0.900 vs 0.916, 0.753 vs 0.749,
    0.330 vs 0.334), because a pancreas query whose predicted record carries a word lifts its same-organ candidates
    above the S = 0 tie with the cross-organ candidates.

    Returns (records in kits, lits, msd order, query_order, P reference records, n_grafted)."""
    import copy
    import json
    pred = {}
    for ds in ("kits", "lits", "msd"):
        for r in json.load(open(os.path.join(root, "corpora", "reissue_2026-10-01", f"corpus_predicted_{ds}.json")))["records"]:
            pred[r["case_id"]] = r
    inp = os.path.join(root, "results", "retrieval", "inputs")
    P = json.load(open(os.path.join(inp, "reference_records_published_corrected_113.json")))["records"]["P"]
    q113 = json.load(open(os.path.join(inp, "relevance_labels_published_corrected_113.json")))["query_order"]
    assert q113 == list(pred) and set(q113) == set(P)
    n = 0
    out = {}
    for q in q113:
        r = copy.deepcopy(pred[q])
        for o, ph in r["organs"].items():
            if "anatomic_location" in core.organ_cats(o):
                w = P[q]["organs"][o].get("anatomic_location")
                if ph.get("anatomic_location") != w:
                    ph["anatomic_location_reissue"] = ph.get("anatomic_location")
                    ph["anatomic_location"] = w
                    n += 1
        out[q] = r
    return out, q113, P, n


def make_scorer(void_fix=False, finding_weighted=False):
    def sim(A, B, mode, weights=None, gamma_min=1):
        return similarity_v(A, B, mode, void_fix=void_fix, finding_weighted=finding_weighted, weights=weights, gamma_min=gamma_min)
    sim.__name__ = f"similarity_v(void_fix={void_fix}, finding_weighted={finding_weighted})"
    return sim


def assert_identity(records, modes=("proposed", "coverage_blind", "imputed_absent", "base"), limit=None):
    """similarity_v with both switches off equals the shipped scorer on every ordered pair of `records`."""
    ids = list(records)[:limit] if limit else list(records)
    n = 0
    for mode in modes:
        for a in ids:
            for b in ids:
                if a == b:
                    continue
                x, y = core.similarity(records[a], records[b], mode), similarity_v(records[a], records[b], mode)
                assert (x is None and y is None) or (x is not None and y is not None and abs(x - y) < 1e-12), (mode, a, b, x, y)
                n += 1
    return n
