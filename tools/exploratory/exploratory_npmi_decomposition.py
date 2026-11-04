"""EXPLORATORY (post hoc): where does improved's NPMI
deficit against TaxoGen (Baby, DBLP) come from?

NPMI@10 averages, over a node's 45 top-10 term pairs, log(p_ij/(p_i p_j)) /
-log p_ij, and scores a pair that never co-occurs as -1. Per dataset, the 5
saved seeds of improved and taxogen, each pair pruned to the smaller size (as
the main comparison), scored on VAL documents (part of the build documents the
trees came from, so values are in-sample; the test documents are not read):

  npmi            the main metric (-1 for never co-occurring pairs)
  npmi_eps        gensim's c_npmi convention: log((p_ij+e)/(p_i p_j)) / -log(p_ij+e), e = 1e-12
  zero_pairs      share of top-10 pairs that never co-occur
  npmi_cooc       NPMI over the co-occurring pairs only
  rare_terms      share of top-10 terms in fewer than 20 val documents
  npmi_no_rare    DIAGNOSTIC re-labelling of improved only: each node's top 10
                  taken from its ranked terms after skipping terms in fewer
                  than 20 BUILD documents (clusters unchanged). Not the main
                  method; reported to locate the deficit, not as a result.

usage: python tools/exploratory/exploratory_npmi_decomposition.py OUT_DIR
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from taxorec import data as D
from taxorec.common import git_info, load_config
from taxorec.pipelines import Layout, corpus_splits
from taxorec.taxonomy.tree import Taxonomy

DATASETS = ["baby_products", "amazon_fashion", "dblp"]
SEEDS = [42, 0, 1, 2, 3]
EPS = 1e-12
RARE = 20


def node_stats(corpus, ids):
    if len(ids) < 2:
        return None
    b = (corpus.term_doc[:, ids] > 0).astype(np.float64)
    co = (b.T @ b).toarray()
    n = corpus.n_docs
    p = np.diag(co) / n
    main, eps, cooc, zero = [], [], [], 0
    for i, j in combinations(range(len(ids)), 2):
        pij = co[i, j] / n
        if pij == 0 or p[i] == 0 or p[j] == 0:
            main.append(-1.0)
            zero += 1
        else:
            v = np.log(pij / (p[i] * p[j])) / -np.log(pij) if pij < 1 else 1.0
            main.append(v)
            cooc.append(v)
        if p[i] > 0 and p[j] > 0:
            eps.append(np.log((pij + EPS) / (p[i] * p[j])) / -np.log(pij + EPS))
    return {"npmi": float(np.mean(main)), "npmi_eps": float(np.mean(eps)) if eps else np.nan,
            "zero_pairs": zero / len(main), "npmi_cooc": float(np.mean(cooc)) if cooc else np.nan,
            "rare_terms": float(np.mean(np.diag(co) < RARE))}


def tree_stats(corpus, tax, pick=None):
    rows = []
    for node in tax.non_root():
        terms = pick(node.terms) if pick else node.terms[:10]
        s = node_stats(corpus, corpus.ids(terms))
        if s:
            rows.append(s)
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}


def main(out_dir):
    res = {"label": "EXPLORATORY (post hoc); val documents, in-sample; test not read", "git": git_info("."),
           "datasets": {}}
    for ds in DATASETS:
        cfg = load_config(f"configs/{ds}.yaml")
        L = Layout(cfg)
        splits = corpus_splits(cfg, D.Corpus.load(L.corpus))
        val, build = splits["val"], splits["build"]
        build_df = dict(zip(build.terms, build.df))

        def no_rare(terms):
            return [t for t in terms if build_df.get(t, 0) >= RARE][:10]

        per_seed = []
        for seed in SEEDS:
            imp = Taxonomy.load(L.out / "taxonomies" / "seeds" / f"improved@seed{seed}.json")
            tg = Taxonomy.load(L.out / "taxonomies" / "seeds" / f"taxogen@seed{seed}.json")
            n = min(imp.size, tg.size)
            imp_m, tg_m = imp.prune_to_size(n), tg.prune_to_size(n)
            row = {"seed": seed, "n": n, "improved": tree_stats(val, imp_m), "taxogen": tree_stats(val, tg_m),
                   "improved_no_rare": tree_stats(val, imp_m, no_rare)}
            per_seed.append(row)
            print(f"{ds} seed {seed} n={n}: " + " | ".join(
                f"{m} npmi={row[m]['npmi']:+.3f} eps={row[m]['npmi_eps']:+.3f} zero={row[m]['zero_pairs']:.3f} "
                f"cooc={row[m]['npmi_cooc']:+.3f} rare={row[m]['rare_terms']:.3f}"
                for m in ("improved", "taxogen", "improved_no_rare")), flush=True)
        keys = list(per_seed[0]["improved"])
        mean = {m: {k: float(np.mean([r[m][k] for r in per_seed])) for k in keys}
                for m in ("improved", "taxogen", "improved_no_rare")}
        diff = {k: [r["improved"][k] - r["taxogen"][k] for r in per_seed] for k in keys}
        diff_nr = {k: [r["improved_no_rare"][k] - r["taxogen"][k] for r in per_seed] for k in keys}
        res["datasets"][ds] = {"per_seed": per_seed, "mean": mean,
                               "improved_minus_taxogen": {k: {"mean": float(np.mean(v)), "per_seed": v}
                                                          for k, v in diff.items()},
                               "improved_no_rare_minus_taxogen": {k: {"mean": float(np.mean(v)), "per_seed": v}
                                                                  for k, v in diff_nr.items()}}
        print(f"== {ds} improved - taxogen: " + " ".join(f"{k}={np.mean(v):+.3f}" for k, v in diff.items()))
        print(f"== {ds} improved(no rare) - taxogen: " + " ".join(f"{k}={np.mean(v):+.3f}" for k, v in diff_nr.items()),
              flush=True)
    with open(Path(out_dir) / "npmi_decomposition.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
