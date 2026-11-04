"""Builds the original TaxoGen on the DBLP BUILD documents (train + val, the
same documents as every main taxonomy) with the settings published by Zhang
et al. (KDD 2018) for DBLP: K = 5 children per node, delta (filter_thre) =
0.25, and the original code's other values (n_expand 100, n_cluster_iter 2).
Our main run uses the values chosen by tuning on val (K = 4, delta = 0.3).

Purpose: one of the controlled checks of the gap between our TaxoGen
relation accuracy and the published 0.775. Nothing is scored here; the test
documents are not read. Taxonomies are written next to the main ones as
taxogen_paper@seed<S>.json, which `tools/amendment1.py eval` scores.

usage: python tools/exploratory/build_taxogen_paper_settings.py SEED [SEED ...]
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from taxorec import data as D
from taxorec.common import load_config
from taxorec.pipelines import Layout, _build, corpus_splits

SPEC = {"type": "taxogen_original",
        "taxogen_original": {"n_cluster": 5, "filter_thre": 0.25, "n_expand": 100, "n_cluster_iter": 2}}


def main(seeds):
    cfg = load_config("configs/dblp.yaml")
    L = Layout(cfg)
    build = corpus_splits(cfg, D.Corpus.load(L.corpus))["build"]
    out = L.out / "taxonomies" / "amendment"
    out.mkdir(parents=True, exist_ok=True)

    def one(seed):
        t0 = time.time()
        tax = _build(cfg, SPEC, build, "taxogen_paper", lambda m: print(f"[seed {seed}] {m}", flush=True), seed)
        tax.save(out / f"taxogen_paper@seed{seed}.json")
        print(f"[taxogen_paper] seed {seed}: {tax.size} nodes ({(time.time() - t0) / 60:.0f} min)", flush=True)
        return tax

    with ThreadPoolExecutor(max_workers=len(seeds)) as pool:
        list(pool.map(one, seeds))
    print("[taxogen_paper] done", flush=True)


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]])
