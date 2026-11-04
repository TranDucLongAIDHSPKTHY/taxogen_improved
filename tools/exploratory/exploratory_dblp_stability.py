"""EXPLORATORY (post hoc): why are the DBLP improved trees
small and seed-dependent (19-51 nodes over the 5 main seeds), and would a
multi-seed tuning rule or a larger per-node sample help? The method is
not changed; this is reported as a diagnosed limitation with tested remedies.

part A (`stability`, no builds): for every method and dataset, over the saved
  5-seed trees: node counts, root children, and the agreement of the level-1
  document partitions between seeds (adjusted Rand index on VAL documents; a
  document goes to the level-1 node whose top-10 terms it contains most often,
  documents matching none are left out of that pair).
part B (`builds`, DBLP, built on TRAIN, scored on VAL, test not read):
  B1 the 18-configuration tuning grid of improved with seeds 0 and 1 (seed 42
     is the saved tuning run), and the selection rule applied to
     seed-averaged metrics instead of one seed;
  B2 the tuned configuration with split_max_docs 50,000 instead of 20,000
     (more documents per node for HDBSCAN), seeds 42/0/1.
  Rows are appended to the JSON after every build (survives a power cut).

usage: python tools/exploratory/exploratory_dblp_stability.py OUT_DIR stability|builds
"""
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

from taxorec import data as D
from taxorec.common import git_info, load_config
from taxorec.pipelines import (Layout, _apply_dotted, _build, _flat_metrics, _method_spec, corpus_splits,
                               param_grid, relation_summary, select_params)
from taxorec.taxonomy.evaluate import evaluate_intrinsic
from taxorec.taxonomy.tree import Taxonomy

DATASETS = ["baby_products", "amazon_fashion", "dblp"]
METHODS = ["improved", "taxogen", "sbert_kmeans", "hclus", "hlda"]
SEEDS = [42, 0, 1, 2, 3]
N_DOCS = 60000


def level1_labels(corpus, tax, docs):
    nodes = tax.children("root")
    cols = []
    for n in nodes:
        ids = corpus.ids(n.terms[:10])
        cols.append(np.asarray((corpus.doc_term[docs][:, ids] > 0).sum(axis=1)).ravel())
    m = np.stack(cols, axis=1) if cols else np.zeros((len(docs), 0))
    lab = m.argmax(axis=1) if m.shape[1] else np.full(len(docs), -1)
    lab[m.max(axis=1) == 0] = -1
    return lab


def stability(out_dir):
    rng = np.random.default_rng(0)
    res = {"label": "EXPLORATORY; saved trees, val documents", "git": git_info("."), "datasets": {}}
    for ds in DATASETS:
        cfg = load_config(f"configs/{ds}.yaml")
        L = Layout(cfg)
        val = corpus_splits(cfg, D.Corpus.load(L.corpus))["val"]
        docs = np.sort(rng.choice(val.n_docs, min(N_DOCS, val.n_docs), replace=False))
        res["datasets"][ds] = {}
        for m in METHODS:
            trees = {s: Taxonomy.load(L.out / "taxonomies" / "seeds" / f"{m}@seed{s}.json") for s in SEEDS}
            labels = {s: level1_labels(val, t, docs) for s, t in trees.items()}
            aris, both = [], []
            for a, b in itertools.combinations(SEEDS, 2):
                ok = (labels[a] >= 0) & (labels[b] >= 0)
                both.append(float(ok.mean()))
                aris.append(float(adjusted_rand_score(labels[a][ok], labels[b][ok])) if ok.sum() > 1 else float("nan"))
            sizes = [t.size for t in trees.values()]
            res["datasets"][ds][m] = {"n_nodes": sizes, "mean": float(np.mean(sizes)), "sd": float(np.std(sizes, ddof=1)),
                                      "cv": float(np.std(sizes, ddof=1) / np.mean(sizes)),
                                      "root_children": [len(t.children("root")) for t in trees.values()],
                                      "level1_ari_mean": float(np.nanmean(aris)), "level1_ari_min": float(np.nanmin(aris)),
                                      "share_docs_labelled_in_both": float(np.mean(both))}
            r = res["datasets"][ds][m]
            print(f"{ds:15s} {m:13s} nodes {r['n_nodes']} cv={r['cv']:.2f} root {r['root_children']} "
                  f"ARI(level1) mean={r['level1_ari_mean']:.2f} min={r['level1_ari_min']:.2f} "
                  f"labelled={r['share_docs_labelled_in_both']:.2f}", flush=True)
    with open(Path(out_dir) / "stability_seeds.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


def builds(out_dir):
    cfg = load_config("configs/dblp.yaml")
    L = Layout(cfg)
    splits = corpus_splits(cfg, D.Corpus.load(L.corpus))
    train, val = splits["train"], splits["val"]
    path = Path(out_dir) / "dblp_stability_builds.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else \
        {"label": "EXPLORATORY; built on train, scored on val; test not read", "git": git_info("."), "rows": []}
    done = {(json.dumps(r["params"], sort_keys=True), r["seed"], r["part"]) for r in res["rows"]}
    base = cfg["taxonomy"]["methods"]["improved"]
    grid = cfg["taxonomy"]["tuning"]["grids"]["improved"]
    jobs = []
    for params in param_grid(grid):
        for seed in (0, 1):
            jobs.append(("B1", params, seed))
    tuned = _method_spec(cfg, "improved", lambda m: None)
    for seed in (42, 0, 1):
        jobs.append(("B2", {"builder.split_max_docs": 50000}, seed))

    def struct(tax):
        cands = [c for n in tax.nodes.values() for c in (n.scores or {}).get("candidates", [])]
        return {"root_children": len(tax.children("root")), "candidates": len(cands),
                "rejected": sum(not c.get("kept") for c in cands)}

    for part, params, seed in jobs:
        k = (json.dumps(params, sort_keys=True), seed, part)
        if k in done:
            continue
        spec = copy.deepcopy(base if part == "B1" else tuned)
        for key, value in params.items():
            _apply_dotted(spec, key, value)
        t0 = time.time()
        tax = _build(cfg, spec, train, "improved", lambda m: None, seed)
        row = {"part": part, "params": params, "seed": seed,
               **_flat_metrics(evaluate_intrinsic(val, tax, 10)), **relation_summary(tax), **struct(tax),
               "seconds": round(time.time() - t0)}
        res["rows"].append(row)
        path.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"[stability] {part} {params} seed={seed}: nodes={row['n_nodes']} npmi={row['npmi']:.3f} "
              f"root={row['root_children']} rejected={row['rejected']}/{row['candidates']} ({row['seconds']}s)",
              flush=True)

    # B1 summary: seed 42 rows from the saved tuning run + the two new seeds
    tuning = json.loads((L.tuning / "improved.json").read_text(encoding="utf-8"))["rows"]
    by = {}
    for r in tuning:
        by.setdefault(json.dumps(r["params"], sort_keys=True), {})[42] = r
    for r in res["rows"]:
        if r["part"] == "B1":
            by.setdefault(json.dumps(r["params"], sort_keys=True), {})[r["seed"]] = r
    keys = ["n_nodes", "npmi", "subsumption", "sibling_overlap", "term_coverage", "doc_coverage"]
    avg = []
    for p, seeds in by.items():
        if len(seeds) == 3:
            avg.append({"params": json.loads(p), **{k: float(np.mean([s[k] for s in seeds.values()])) for k in keys},
                        "n_nodes_by_seed": {str(s): v["n_nodes"] for s, v in seeds.items()}})
    rule = cfg["taxonomy"]["tuning"]
    chosen, eligible = select_params(copy.deepcopy(avg), rule)
    res["multi_seed_selection"] = {"chosen": chosen, "n_eligible": len(eligible), "table": avg}
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("multi-seed rule chooses", chosen["params"], "nodes by seed", chosen["n_nodes_by_seed"],
          f"npmi={chosen['npmi']:.3f}", flush=True)


if __name__ == "__main__":
    {"stability": stability, "builds": builds}[sys.argv[2]](sys.argv[1])
