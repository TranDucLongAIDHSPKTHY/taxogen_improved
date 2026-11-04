"""EXPLORATORY (post hoc): how much of the gap between
our TaxoGen relation accuracy and the published one (Zhang et al., KDD 2018,
Table 2: DBLP 0.775) comes from the scoring protocol?

Zhang et al.: every parent-child pair of the full tree, each shown to >= 3 of
10 CS researchers as top-five terms, labelled by majority vote; accuracy =
share of pairs voted valid. Ours: level-matched sample from the size-matched
trees, every annotator judges every pair, accuracy = mean over all votes.

Same responses and exclusions as analyze-human-eval (nothing re-collected).
Per dataset and method:
  vote      mean over all (annotator, item) judgments (our primary score)
  majority  share of items whose majority of annotators judged them valid
            (ties counted as not valid, and separately as valid)
  by level  vote accuracy per child level
  annotators  per-annotator accuracy (min / median / max)
  3-of-n    expected majority-of-3 accuracy when each item is judged by 3
            annotators drawn at random from the pool, as in the published
            protocol (exact, by enumerating all 3-subsets)

usage: python tools/exploratory/exploratory_relation_protocol.py OUT_DIR
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from taxorec.common import git_info, load_config
from taxorec.human_eval import correctness_table, integrity_report, load_key, load_responses
from taxorec.pipelines import Layout

DATASETS = ["baby_products", "amazon_fashion", "dblp"]


def summarize(t):
    items = t.groupby("item_id")["correct"]
    share = items.mean()
    n = items.count()
    maj3 = []
    for item, g in t.groupby("item_id"):
        v = g["correct"].to_numpy(dtype=float)
        subs = list(itertools.combinations(v, 3))
        maj3.append(np.mean([sum(s) >= 2 for s in subs]))
    ann = t.groupby("annotator_id")["correct"].mean()
    return {
        "n_items": int(share.size), "n_annotators": int(t["annotator_id"].nunique()),
        "vote": float(t["correct"].mean()),
        "majority_ties_invalid": float((share > 0.5).mean()),
        "majority_ties_valid": float((share >= 0.5).mean()),
        "majority_of_3_expected": float(np.mean(maj3)),
        "by_level_vote": {int(k): float(v) for k, v in t.groupby("level")["correct"].mean().items()},
        "items_by_level": {int(k): int(v) for k, v in t.groupby("level")["item_id"].nunique().items()},
        "annotators": {"min": float(ann.min()), "median": float(ann.median()), "max": float(ann.max()),
                       "per_annotator": {a: float(x) for a, x in ann.items()}},
        "min_votes_per_item": int(n.min()),
    }


def main(out_dir):
    res = {"label": "EXPLORATORY (post hoc); existing responses only",
           "git": git_info("."), "published_taxogen_relation_accuracy": {"dblp": 0.775, "sp": 0.520},
           "datasets": {}}
    for ds in DATASETS:
        L = Layout(load_config(f"configs/{ds}.yaml"))
        key = load_key(L.human / "batch" / "KEY_DO_NOT_SHARE.json")
        files = sorted((L.human / "responses").glob("*_relation.csv"))
        long = load_responses([str(f) for f in files], "relation")
        excluded = integrity_report(long, "relation", key)["failed_attention"]
        table = correctness_table(long, "relation", key, exclude=excluded)
        res["datasets"][ds] = {m: summarize(g) for m, g in table.groupby("method")}
        res["datasets"][ds]["excluded"] = sorted(excluded)
    with open(Path(out_dir) / "relation_protocol.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    for ds, d in res["datasets"].items():
        for m in ("improved", "taxogen"):
            s = d[m]
            print(f"{ds:15s} {m:9s} items={s['n_items']:3d} ann={s['n_annotators']:2d} vote={s['vote']:.3f} "
                  f"maj={s['majority_ties_invalid']:.3f}/{s['majority_ties_valid']:.3f} maj3={s['majority_of_3_expected']:.3f} "
                  f"levels={ {k: round(v, 3) for k, v in s['by_level_vote'].items()} } n_by_level={s['items_by_level']} "
                  f"ann min/med/max={s['annotators']['min']:.2f}/{s['annotators']['median']:.2f}/{s['annotators']['max']:.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
