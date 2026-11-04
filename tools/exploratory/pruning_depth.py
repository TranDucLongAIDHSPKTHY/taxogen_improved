"""EXPLORATORY (post hoc): which depths does pruning to the matched size remove?

Reads the saved seed-42 trees only (no documents). For each method compared at
matched size, prints the nodes removed at each level when the tree is pruned
to the size m of the smallest tree, as eval-taxonomy does (shallower and larger
nodes are kept first).

usage: python tools/exploratory/pruning_depth.py
"""
import sys
from collections import Counter

from taxorec.common import load_config
from taxorec.pipelines import Layout
from taxorec.taxonomy.tree import Taxonomy

DATASETS = ["baby_products", "amazon_fashion", "dblp"]


def main():
    for ds in DATASETS:
        cfg = load_config(f"configs/{ds}.yaml")
        L = Layout(cfg)
        methods = cfg["evaluation"]["size_matched_methods"]
        trees = {m: Taxonomy.load(L.out / "taxonomies" / "seeds" / f"{m}@seed{cfg['seed']}.json") for m in methods}
        m_size = min(t.size for t in trees.values())
        for m, t in trees.items():
            full = Counter(n.level for n in t.non_root())
            kept = Counter(n.level for n in t.prune_to_size(m_size).non_root())
            removed = {lv: full[lv] - kept.get(lv, 0) for lv in sorted(full) if full[lv] != kept.get(lv, 0)}
            print(f"{ds} m={m_size} {m}: {t.size} nodes, removed by level {removed}")


if __name__ == "__main__":
    sys.exit(main())
