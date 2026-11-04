"""EXPLORATORY (post hoc): 2 x 2 of the two things that
separate the improved builder from TaxoGen-style construction:
  split          docs (cluster the node's documents) | terms (cluster term vectors)
  representation SBERT (documents: SBERT; terms: context SBERT, the tuned
                 encoder) | word2vec (documents: mean word2vec vector of their
                 tokens; terms: word2vec, as the ablation's terms+word2vec row)
Every other builder setting is the tuned improved configuration. The
docs+word2vec cell needs a document embedding the package does not have, so
it is defined here (W2VDocs); the other three cells use the package encoders.

Like sensitivity: built on the train documents, scored on val; the test
documents are not read. Seeds 42/0/1. Reported at full size and with each
pair of cells that differ in one factor pruned to the smaller tree's size.

usage: python tools/exploratory/exploratory_split_x_encoder.py OUT_DIR DATASET [DATASET ...]
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

from taxorec import data as D
from taxorec.common import git_info, load_config
from taxorec.models.taxogen_improved import BuilderConfig, TaxonomyBuilder
from taxorec.pipelines import Layout, _flat_metrics, _method_spec, corpus_splits, get_encoder
from taxorec.taxonomy.components import Word2VecEncoder
from taxorec.taxonomy.evaluate import evaluate_intrinsic

SEEDS = [42, 0, 1]
KEEP = ["n_nodes", "npmi", "subsumption", "sibling_overlap", "term_coverage", "doc_coverage"]
CELLS = [("docs", "sbert"), ("terms", "sbert"), ("docs", "word2vec"), ("terms", "word2vec")]
PAIRS = [(("docs", "sbert"), ("terms", "sbert")), (("docs", "word2vec"), ("terms", "word2vec")),
         (("docs", "sbert"), ("docs", "word2vec")), (("terms", "sbert"), ("terms", "word2vec"))]


class W2VDocs(Word2VecEncoder):
    """word2vec term vectors, plus documents embedded as the mean vector of
    their (phrase-merged) tokens, so the docs split can run on word2vec."""

    def __init__(self, base: Word2VecEncoder, corpus: D.Corpus):
        super().__init__(base.kv)
        self.corpus = corpus
        self.name = "word2vec+meandocs"

    def encode_docs(self, rows) -> np.ndarray:
        out = np.zeros((len(rows), self.kv.vector_size), dtype=np.float32)
        for i, toks in enumerate(self.corpus.get_docs(np.asarray(rows, dtype=np.int64))):
            ids = [self.kv.key_to_index[t] for t in toks if t in self.kv.key_to_index]
            if ids:
                out[i] = self.kv.vectors[ids].mean(axis=0)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return out / norms


def metrics(val, tax, top_k):
    m = _flat_metrics(evaluate_intrinsic(val, tax, top_k))
    return {k: m[k] for k in KEEP}


def build(cfg, base, train, split, rep, seed):
    builder = copy.deepcopy(base["builder"])
    builder.update({"split": split, "seed": seed})
    if rep == "sbert":
        enc = get_encoder(cfg, base["encoder"], train, seed)          # sbert_ctx, the tuned encoder
    else:
        w2v = get_encoder(cfg, "word2vec", train, seed)
        enc = W2VDocs(w2v, train) if split == "docs" else w2v
    return TaxonomyBuilder(BuilderConfig.from_dict(builder), train, enc,
                           method=f"expl_{split}_{rep}", log=lambda m: None).build()


def run(ds, out_dir):
    cfg = load_config(f"configs/{ds}.yaml")
    L = Layout(cfg)
    splits = corpus_splits(cfg, D.Corpus.load(L.corpus))
    train, val = splits["train"], splits["val"]
    top_k = cfg["evaluation"].get("top_k", 10)
    base = _method_spec(cfg, "improved", lambda m: None)
    rows = []
    for seed in SEEDS:
        trees = {}
        for split, rep in CELLS:
            t0 = time.time()
            trees[(split, rep)] = build(cfg, base, train, split, rep, seed)
            full = metrics(val, trees[(split, rep)], top_k)
            rows.append({"seed": seed, "split": split, "representation": rep, "size": "full", **full})
            print(f"[exploratory] {ds} seed={seed} {split}+{rep}: {full} ({time.time() - t0:.0f}s)", flush=True)
        for a, b in PAIRS:
            n = min(trees[a].size, trees[b].size)
            for cell in (a, b):
                rows.append({"seed": seed, "split": cell[0], "representation": cell[1],
                             "size": f"matched:{a[0]}+{a[1]}|{b[0]}+{b[1]}", "matched_n": n,
                             **(metrics(val, trees[cell].prune_to_size(n), top_k) if n > 0 else {})})
    result = {"label": "EXPLORATORY (post hoc); built on train, scored on val; "
                       "test documents not read",
              "git": git_info("."), "dataset": ds, "seeds": SEEDS, "base_builder": base["builder"],
              "base_encoder": base["encoder"], "rows": rows}
    with open(Path(out_dir) / f"split_x_encoder_{ds}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for ds in sys.argv[2:]:
        run(ds, out)
    print("[exploratory] done")
