"""EXPLORATORY (post hoc): is the relation-accuracy difference (improved -
taxogen) robust to WHICH and HOW MANY annotators judged it?

Same responses and exclusions as analyze-human-eval.
  leave-one-out   the difference with each annotator removed in turn
  subsets of k    for k = 3..n, all (or 2,000 random) k-annotator subsets:
                  share of subsets in which improved > taxogen, and the median
                  difference; k = 3 mimics Zhang et al. (>= 3 judgments a pair)
  per annotator   each annotator's own difference (sign test over annotators
                  is what "10/10 favour improved" refers to)

usage: python tools/exploratory/exploratory_annotator_robustness.py OUT_DIR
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


def diff(table, anns):
    t = table[table["annotator_id"].isin(anns)]
    m = t.groupby("method")["correct"].mean()
    return float(m["improved"] - m["taxogen"])


def main(out_dir):
    rng = np.random.default_rng(2026)
    res = {"label": "EXPLORATORY (post hoc); existing responses only", "git": git_info("."), "datasets": {}}
    for ds in DATASETS:
        L = Layout(load_config(f"configs/{ds}.yaml"))
        key = load_key(L.human / "batch" / "KEY_DO_NOT_SHARE.json")
        files = sorted((L.human / "responses").glob("*_relation.csv"))
        long = load_responses([str(f) for f in files], "relation")
        excluded = integrity_report(long, "relation", key)["failed_attention"]
        table = correctness_table(long, "relation", key, exclude=excluded)
        anns = sorted(table["annotator_id"].unique())
        full = diff(table, anns)
        loo = {a: diff(table, [b for b in anns if b != a]) for a in anns}
        own = {a: diff(table, [a]) for a in anns}
        subsets = {}
        for k in range(3, len(anns) + 1):
            combos = list(itertools.combinations(anns, k))
            if len(combos) > 2000:
                combos = [tuple(rng.choice(anns, k, replace=False)) for _ in range(2000)]
            d = np.array([diff(table, list(c)) for c in combos])
            subsets[k] = {"n_subsets": len(combos), "share_positive": float((d > 0).mean()),
                          "median": float(np.median(d)), "p05": float(np.percentile(d, 5)),
                          "min": float(d.min())}
        res["datasets"][ds] = {"n_annotators": len(anns), "excluded": sorted(excluded), "diff": full,
                               "leave_one_out": {"min": min(loo.values()), "max": max(loo.values()), "all": loo},
                               "per_annotator": own, "n_favouring_improved": int(sum(v > 0 for v in own.values())),
                               "subsets": subsets}
        s3 = subsets[3]
        print(f"{ds:15s} n_ann={len(anns)} diff={full:+.3f} LOO=[{min(loo.values()):+.3f}, {max(loo.values()):+.3f}] "
              f"own>0: {res['datasets'][ds]['n_favouring_improved']}/{len(anns)} | k=3: positive in "
              f"{s3['share_positive']:.1%} of {s3['n_subsets']} subsets, median {s3['median']:+.3f}, min {s3['min']:+.3f} "
              f"| k=5: {subsets[5]['share_positive']:.1%}")
    with open(Path(out_dir) / "annotator_robustness.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
