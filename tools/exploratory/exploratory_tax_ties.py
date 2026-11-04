"""EXPLORATORY diagnostic: why do the taxonomy-only recommenders Tax(X) score
0 on every top-k metric?

Hypothesis: TaxonomyKNN scores are sums of shared path-prefix depths, so
thousands of items share each score (often 0), and the pessimistic tie rule
of target_ranks puts the target after all of them.

Uses the VALIDATION item of each user (history = train), as the tuning step
does; the test items are not read. For a random sample of users it counts,
for the target, the items scoring strictly higher (n_greater) and equally
(n_equal), and ranks the target three ways: pessimistic (the protocol:
greater + equal), expected under random tie-breaking (greater + equal / 2)
and optimistic (greater). Sem (continuous cosine) is the contrast.

usage: python tools/exploratory/exploratory_tax_ties.py OUT_DIR DATASET [DATASET ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

from taxorec.common import git_info, load_config, read_jsonl
from taxorec.models.recommenders import ContentKNN, TaxonomyKNN
from taxorec.pipelines import Layout, item_paths
from taxorec.recommend import Split

N_USERS = 20000
BATCH = 500
KS = (10, 20)


def metrics(ranks):
    out = {}
    for k in KS:
        hit = ranks < k
        out[f"recall@{k}"] = float(hit.mean())
        out[f"ndcg@{k}"] = float(np.where(hit, 1 / np.log2(np.where(hit, ranks, 0) + 2), 0).mean())
    return out


def diagnose(model, history, users, targets):
    model.fit(history)
    greater, equal, zero, distinct = [], [], [], []
    for s in range(0, len(users), BATCH):
        u, t = users[s:s + BATCH], targets[s:s + BATCH]
        sc = model.score(u).astype(np.float64)
        h = history[u].tocoo()
        sc[h.row, h.col] = np.nan                     # history items are excluded, as in target_ranks
        ts = sc[np.arange(len(u)), t]
        valid = ~np.isnan(sc)
        greater.append(((sc > ts[:, None]) & valid).sum(1))
        equal.append(((sc == ts[:, None]) & valid).sum(1) - 1)   # other items tied with the target
        zero.append(ts == 0)
        distinct += [len(np.unique(row[~np.isnan(row)])) for row in sc]
    g, e = np.concatenate(greater), np.concatenate(equal)
    ranks = {"pessimistic (protocol)": g + e, "expected (random ties)": g + e / 2.0, "optimistic": g}
    return {
        "target_score_is_zero": float(np.concatenate(zero).mean()),
        "items_tied_with_target": {"median": float(np.median(e)), "p10": float(np.percentile(e, 10)),
                                   "min": int(e.min())},
        "items_scoring_higher": {"median": float(np.median(g)), "p10": float(np.percentile(g, 10))},
        "distinct_scores_per_user": {"median": float(np.median(distinct))},
        "share_users_target_tied_with_over_20_items": float((e > 20).mean()),
        "metrics": {name: metrics(r) for name, r in ranks.items()},
    }


def main(out_dir, datasets):
    result = {"label": "EXPLORATORY diagnostic; validation items only, test items not read",
              "git": git_info("."), "n_users_sampled": N_USERS, "datasets": {}}
    for ds in datasets:
        cfg = load_config(f"configs/{ds}.yaml")
        L = Layout(cfg)
        split = Split.load(L.split)
        users, targets = split.eval_users("valid")
        rng = np.random.default_rng(cfg.get("seed", 0))
        pick = np.sort(rng.choice(len(users), min(N_USERS, len(users)), replace=False))
        users, targets = users[pick], targets[pick]
        history = split.history(include_valid=False)
        names = [t for t in cfg["rec"].get("taxonomies", []) if t != "gold"]
        paths = item_paths(cfg, read_jsonl(L.items), names)
        res = {"n_items": int(split.n_items),
               "Sem": diagnose(ContentKNN(np.load(L.item_emb)), history, users, targets)}
        for name in names:
            res[f"Tax({name})"] = diagnose(TaxonomyKNN(paths[name]), history, users, targets)
            res[f"Tax({name})"]["items_with_a_path"] = float(np.mean([bool(p) for p in paths[name]]))
        result["datasets"][ds] = res
        print(f"[exploratory] {ds} done", flush=True)
    with open(Path(out_dir) / "tax_ties.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
