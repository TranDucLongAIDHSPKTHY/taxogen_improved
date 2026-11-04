"""EXPLORATORY (post hoc): is the higher NPMI of the
k-means document-split variant in the ablation only a matter of tree size?

Like sensitivity: built on the train documents, scored on val (the
development split); the test documents are not read. The tuned improved
builder (HDBSCAN) is compared with the same builder using spherical k-means
(every other setting unchanged) for several k, over 3 seeds, at full size and
with both trees pruned to the smaller one's size (as in the main comparison).

usage: python tools/exploratory/exploratory_kmeans_vs_hdbscan.py OUT_DIR DATASET [DATASET ...]
"""
import copy
import json
import sys
import time
from pathlib import Path

from taxorec import data as D
from taxorec.common import git_info, load_config
from taxorec.pipelines import Layout, _build, _flat_metrics, _method_spec, corpus_splits
from taxorec.taxonomy.evaluate import evaluate_intrinsic

KS = [3, 4, 5, 6, 8]
SEEDS = [42, 0, 1]
KEEP = ["n_nodes", "npmi", "subsumption", "sibling_overlap", "term_coverage", "doc_coverage"]


def metrics(val, tax, top_k):
    m = _flat_metrics(evaluate_intrinsic(val, tax, top_k))
    return {k: m[k] for k in KEEP}


def run(ds, out_dir):
    cfg = load_config(f"configs/{ds}.yaml")
    L = Layout(cfg)
    splits = corpus_splits(cfg, D.Corpus.load(L.corpus))
    train, val = splits["train"], splits["val"]
    top_k = cfg["evaluation"].get("top_k", 10)
    base = _method_spec(cfg, "improved", lambda m: None)
    variants = {"hdbscan": base}
    for k in KS:
        spec = copy.deepcopy(base)
        spec["builder"].update({"clusterer": "kmeans", "k": k})
        variants[f"kmeans_k{k}"] = spec
    rows = []
    for seed in SEEDS:
        trees = {}
        for name, spec in variants.items():
            t0 = time.time()
            trees[name] = _build(cfg, spec, train, f"expl_{name}", lambda m: None, seed)
            full = metrics(val, trees[name], top_k)
            rows.append({"seed": seed, "variant": name, "size": "full", **full})
            print(f"[exploratory] {ds} seed={seed} {name}: {full} ({time.time() - t0:.0f}s)", flush=True)
        h = trees["hdbscan"]
        for name, t in trees.items():
            if name == "hdbscan":
                continue
            n = min(h.size, t.size)
            for which, tree in (("hdbscan", h), (name, t)):
                rows.append({"seed": seed, "variant": which, "size": f"matched_to_{name}", "matched_n": n,
                             **metrics(val, tree.prune_to_size(n), top_k)})
    result = {"label": "EXPLORATORY (post hoc); built on train, scored on val; "
                       "test documents not read",
              "git": git_info("."), "dataset": ds, "seeds": SEEDS, "ks": KS,
              "base_builder": base["builder"], "rows": rows}
    with open(Path(out_dir) / f"kmeans_vs_hdbscan_{ds}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for ds in sys.argv[2:]:
        run(ds, out)
    print("[exploratory] done")
