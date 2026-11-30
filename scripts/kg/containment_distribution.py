"""Containment is nearly constant in the frozen corpora: a recount from the corpus files (CMPB limitations, 2026-11-30).

Question (study lead, 2026-11-30): is containment almost always "boundary" wherever it is derived, and is there a
result file to cite? Yes. In the FROZEN corpora the containment field was derived with the raw-overlap rule
(contained iff >= 90 % of the lesion's voxels lie inside the organ mask). The reference label maps (KiTS23, LiTS, MSD)
and the FLARE23 label maps are mutually exclusive — a lesion voxel is never also an organ voxel — so the raw overlap of
every reference lesion is 0 and every tumor-bearing reference entry reads "boundary"; the same holds for the frozen
576-case predicted FLARE23 corpus of the reasoning suite (exclusive argmax labels). Only the predicted single-organ
records (overlapping organ and tumor masks) carry a mix. The closed rule of the manuscript (Equation 1: the organ mask
hole-filled over the lesion, 3-voxel dilation, R >= 0.9; "containment v2", extractor fix of 2026-09-16) was applied to
the same masks after the freeze and is shipped as SIDE corpora in corpora/containment_v2/ (deliberately outside the
loader's glob; see its README): results/kg/containment_reextraction_113_gt.json, _113_predicted.json and
_flare23.json. Table E.3's containment precision (0.872) is under the closed rule; every frozen retrieval and
reasoning number uses the frozen (raw-rule) corpora. The FLARE23 retrieval-pool records never derived the field
(all "none"; results/retrieval/scan_identity/scan_identity_2026-11-28.json, flare23_containment).

Counts containment over tumor-bearing organ entries (has_tumor true) in every corpus file, frozen and v2, and checks
the frozen/v2 counts against the three re-extraction result files.
-> results/kg/containment_distribution_<date>.json
"""
import collections
import datetime
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
DATE = datetime.date.today().isoformat()
OUT = os.path.join(ROOT, "results", "kg", f"containment_distribution_{DATE}.json")

FILES = {
    "frozen": {
        "reference kits": "corpora/corpus_gt_kits.json", "reference lits": "corpora/corpus_gt_lits.json",
        "reference msd": "corpora/corpus_gt_msd.json",
        "predicted kits": "corpora/corpus_predicted_kits.json", "predicted lits": "corpora/corpus_predicted_lits.json",
        "predicted msd": "corpora/corpus_predicted_msd.json",
        "predicted flare23 (576, reasoning suite)": "corpora/corpus_predicted_flare23.json",
        "flare23 reference records (1,312, pre-dedup pool)": "corpora/corpus_flare23_kg.json",
        "flare23 reference records (1,198, de-duplicated 1,311 pool)": "corpora/reissue_2026-10-03/corpus_flare23_kg_dedup_1311.json",
    },
    "closed_rule_v2_side_corpora": {
        "reference kits": "corpora/containment_v2/corpus_gt_kits_containment_v2.json",
        "reference lits": "corpora/containment_v2/corpus_gt_lits_containment_v2.json",
        "reference msd": "corpora/containment_v2/corpus_gt_msd_containment_v2.json",
        "predicted kits": "corpora/containment_v2/corpus_predicted_kits_containment_v2.json",
        "predicted lits": "corpora/containment_v2/corpus_predicted_lits_containment_v2.json",
        "predicted msd": "corpora/containment_v2/corpus_predicted_msd_containment_v2.json",
        "predicted flare23 (576, reasoning suite)": "corpora/containment_v2/corpus_predicted_flare23_containment_v2.json",
    },
}


def records(path):
    d = json.load(open(os.path.join(ROOT, path)))
    r = d["records"] if isinstance(d, dict) and "records" in d else d
    return list(r.values()) if isinstance(r, dict) else r


def count(path):
    c = collections.Counter(); n_rec = 0
    for rec in records(path):
        n_rec += 1
        for o, ph in rec["organs"].items():
            if ph.get("has_tumor"):
                c[ph.get("containment", "missing")] += 1
    return {"n_records": n_rec, "n_tumor_bearing_entries": sum(c.values()), "containment": dict(sorted(c.items()))}


def main():
    out = {"note": __doc__, "date": DATE, "rule_frozen": "contained iff >= 90 % of the lesion voxels lie inside the organ mask (raw overlap)",
           "rule_closed_v2": "Equation 1: organ mask hole-filled over the lesion, 3-voxel dilation, R >= 0.9 (extractor fix 2026-09-16)",
           "counts": {}}
    for arm, files in FILES.items():
        out["counts"][arm] = {k: count(v) | {"file": v} for k, v in files.items()}
    fro, v2 = out["counts"]["frozen"], out["counts"]["closed_rule_v2_side_corpora"]
    agg = lambda blk, keys: dict(sum((collections.Counter(blk[k]["containment"]) for k in keys), collections.Counter()))
    ref = ("reference kits", "reference lits", "reference msd"); prd = ("predicted kits", "predicted lits", "predicted msd")
    out["summary"] = {
        "reference_113_frozen": agg(fro, ref), "reference_113_closed_rule": agg(v2, ref),
        "predicted_113_frozen": agg(fro, prd), "predicted_113_closed_rule": agg(v2, prd),
        "flare23_576_frozen": fro["predicted flare23 (576, reasoning suite)"]["containment"],
        "flare23_576_closed_rule": v2["predicted flare23 (576, reasoning suite)"]["containment"],
        "flare23_pool_1312_frozen": fro["flare23 reference records (1,312, pre-dedup pool)"]["containment"],
        "flare23_pool_1198_frozen": fro["flare23 reference records (1,198, de-duplicated 1,311 pool)"]["containment"],
    }
    s = out["summary"]
    assert s["reference_113_frozen"] == {"boundary": 113}, s["reference_113_frozen"]
    assert s["flare23_576_frozen"] == {"boundary": 260}, s["flare23_576_frozen"]
    assert set(s["flare23_pool_1312_frozen"]) == {"none"} and set(s["flare23_pool_1198_frozen"]) == {"none"}
    # the three re-extraction result files say the same
    g = json.load(open(os.path.join(ROOT, "results", "kg", "containment_reextraction_113_gt.json")))["summary"]
    f = json.load(open(os.path.join(ROOT, "results", "kg", "containment_reextraction_flare23.json")))
    p = json.load(open(os.path.join(ROOT, "results", "kg", "containment_reextraction_113_predicted.json")))["summary_containment"]
    for ds in ("kits", "lits", "msd"):
        assert g[ds]["old"] == fro[f"reference {ds}"]["containment"] and g[ds]["v2"] == v2[f"reference {ds}"]["containment"], ds
        pv = {k: v for k, v in p[ds]["v2"].items() if k != "none"}
        assert pv == v2[f"predicted {ds}"]["containment"], (ds, pv, v2[f"predicted {ds}"]["containment"])
    assert f["containment_old"] == s["flare23_576_frozen"] and f["containment_v2"] == s["flare23_576_closed_rule"]
    out["consistent_with"] = ["results/kg/containment_reextraction_113_gt.json (summary)",
                              "results/kg/containment_reextraction_113_predicted.json (summary_containment, v2; tumor-bearing entries only)",
                              "results/kg/containment_reextraction_flare23.json (containment_old, containment_v2)"]
    json.dump(out, open(OUT, "w"), indent=1)
    for k, v in s.items():
        print(f"{k:32s} {v}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
