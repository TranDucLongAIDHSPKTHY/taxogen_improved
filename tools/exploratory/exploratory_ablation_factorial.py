"""EXPLORATORY (post hoc): factorial analysis of the
ablation grid split {docs, terms} x clusterer {hdbscan, kmeans} x relation
{none, cos, bm25, bm25cos} (3 seeds, test documents), from the rows
ablation already saved (eval/ablation.json); nothing is rebuilt or re-scored.

Coding fixed before fitting: split and clusterer as +-0.5 contrasts, so each
main effect is the difference averaged over the other factor's levels
(docs - terms, kmeans - hdbscan) and the product is the 2x2 interaction;
relation as treatment contrasts against 'none'. Per dataset and pooled (with
dataset fixed effects), OLS with HC3 standard errors:
  M1  npmi ~ split + clusterer + split:clusterer + relation
  M2  M1 + log(n_nodes)   (n_nodes is itself a result of the factors, so M2
      reads as "effect not carried by tree size", not as a causal estimate)
for two outcomes: npmi (term coherence) and subsumption (parent-child
document containment, the property relation scoring is meant to improve).

usage: python tools/exploratory/exploratory_ablation_factorial.py OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from taxorec.common import git_info

DATASETS = ["baby_products", "amazon_fashion", "dblp"]
BASE = {"reduce": "umap", "split_min_df": 10, "split_attach_min_sim": 0.0, "center": True,
        "encoder": "sbert_ctx", "relation_profile": "top"}
TERMS = ["s", "c", "s:c", "C(relation, Treatment('none'))[T.cos]", "C(relation, Treatment('none'))[T.bm25]",
         "C(relation, Treatment('none'))[T.bm25cos]", "np.log(n_nodes)"]
NAMES = {"s": "split: docs - terms", "c": "clusterer: kmeans - hdbscan", "s:c": "interaction split x clusterer",
         TERMS[3]: "relation: cos - none", TERMS[4]: "relation: bm25 - none", TERMS[5]: "relation: bm25cos - none",
         TERMS[6]: "log(n_nodes)"}


def grid_rows(ds):
    rows = [r for r in json.load(open(f"outputs/{ds}/eval/ablation.json"))
            if all(r.get(k) == v for k, v in BASE.items())]
    df = pd.DataFrame(rows)
    df["dataset"] = ds
    df["s"] = np.where(df["split"] == "docs", 0.5, -0.5)
    df["c"] = np.where(df["clusterer"] == "kmeans", 0.5, -0.5)
    return df


def fit(df, formula):
    m = smf.ols(formula, data=df).fit(cov_type="HC3")
    ci = m.conf_int()
    return {"n": int(m.nobs), "r2": float(m.rsquared),
            "effects": {NAMES[t]: {"coef": float(m.params[t]), "ci95": [float(ci.loc[t, 0]), float(ci.loc[t, 1])],
                                   "p": float(m.pvalues[t])} for t in TERMS if t in m.params}}


def main(out_dir):
    frames = {ds: grid_rows(ds) for ds in DATASETS}
    result = {"label": "EXPLORATORY (post hoc); saved ablation rows only, nothing re-scored",
              "git": git_info("."), "models": {}}
    for y in ("npmi", "subsumption"):
        m1 = f"{y} ~ s + c + s:c + C(relation, Treatment('none'))"
        m2 = m1 + " + np.log(n_nodes)"
        for ds, df in list(frames.items()) + [("pooled", pd.concat(frames.values()))]:
            ok = df[np.isfinite(df[y].astype(float)) & (df["n_nodes"] >= 2)].copy()
            fe = " + C(dataset)" if ds == "pooled" else ""
            result["models"][f"{y}/{ds}"] = {"n_rows": int(len(df)), "n_used": int(len(ok)),
                                            "M1": fit(ok, m1 + fe), "M2": fit(ok, m2 + fe),
                                            "cell_means": ok.groupby(["split", "clusterer"])[[y, "n_nodes"]].mean()
                                                            .reset_index().to_dict("records")}
    with open(Path(out_dir) / "ablation_factorial.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    for ds, r in result["models"].items():
        print(f"== {ds} (used {r['n_used']}/{r['n_rows']})")
        for mod in ("M1", "M2"):
            print(f"  {mod} R2={r[mod]['r2']:.2f}")
            for name, e in r[mod]["effects"].items():
                print(f"    {name:32s} {e['coef']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}] p={e['p']:.2g}")


if __name__ == "__main__":
    main(sys.argv[1])
