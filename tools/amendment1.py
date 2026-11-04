"""Additions made after the main results (amendment 1): LLM baseline, LLM judge,
and the one extra test read. See "Additional baselines" in README.md.

    python tools/amendment1.py build-llm DATASET [--seeds 42 0 1 2 3] [--on train|build]
        llm_topdown taxonomies; --on train (scored on val) is the format smoke run,
        --on build writes outputs/<ds>/taxonomies/amendment/llm_topdown@seed<S>.json
    python tools/amendment1.py calibrate-judge
        the LLM judge on every human-judged item of the three datasets
    python tools/amendment1.py judge-dblp
        judge relation accuracy on every edge of the DBLP trees (not used: the judge failed calibration)
    python tools/amendment1.py eval
        the single `amendment-1` read of the test documents

All API traffic goes through taxorec.llm (cached in outputs/_llm_cache).
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from taxorec import data as D
from taxorec.common import git_info, load_config, write_json
from taxorec.llm import ChatClient
from taxorec.models.llm_topdown import LLMTopDownBuilder, LLMTopDownConfig
from taxorec.pipelines import Layout, corpus_splits, get_encoder
from taxorec.taxonomy.tree import Taxonomy

DATASETS = ["baby_products", "amazon_fashion", "dblp"]
DOMAIN = {"amazon_fashion": "Amazon customer reviews of fashion products (clothing, shoes, jewelry, accessories)",
          "baby_products": "Amazon customer reviews of baby products",
          "dblp": "titles of computer science research papers"}
MODEL = "qwen3:14b"          # local, via Ollama (Q4_K_M)
CACHE = Path("outputs/_llm_cache")


def client(log=print) -> ChatClient:
    return ChatClient(MODEL, CACHE, temperature=0.0, backend="ollama", num_ctx=16384, log=log)


def build_llm(ds: str, seeds: list[int], on: str) -> None:
    cfg = load_config(f"configs/{ds}.yaml")
    L = Layout(cfg)
    splits = corpus_splits(cfg, D.Corpus.load(L.corpus))
    corpus = splits[on]
    out = L.out / "taxonomies" / "amendment"
    out.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        t0 = time.time()
        cl = client()
        enc = get_encoder(cfg, "sbert_ctx", corpus, seed)
        b = LLMTopDownBuilder(LLMTopDownConfig(model=MODEL, domain=DOMAIN[ds], seed=seed), corpus, enc, cl,
                              log=lambda m: print(m, flush=True))
        tax = b.build()
        tax.params.update({"built_on": on, "git": git_info(".")})
        name = f"llm_topdown@seed{seed}" + ("" if on == "build" else f".{on}")
        tax.save(out / f"{name}.json")
        msg = f"[llm_topdown] {ds} seed {seed} on {on}: {tax.size} nodes, {tax.params['llm_stats']} " \
              f"({(time.time() - t0) / 60:.1f} min)"
        if on == "train":       # smoke run: outline + val metrics next to improved built the same way
            from taxorec.pipelines import _build, _flat_metrics, _method_spec
            from taxorec.taxonomy.evaluate import evaluate_intrinsic
            val = splits["val"]
            for n in tax.non_root():
                if n.level <= 2:
                    msg += f"\n  {'    ' * (n.level - 1)}{n.scores.get('name', '')} ({n.n_docs} docs): {', '.join(n.terms[:6])}"
            imp = _build(cfg, _method_spec(cfg, "improved", lambda m: None), corpus, "improved", lambda m: None, seed)
            k = min(imp.size, tax.size)
            for label, t in (("llm full", tax), ("improved full", imp), (f"llm @{k}", tax.prune_to_size(k)),
                             (f"improved @{k}", imp.prune_to_size(k))):
                m = _flat_metrics(evaluate_intrinsic(val, t, 10))
                msg += f"\n  val {label:16s}: " + " ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}"
                                                           for a, b in m.items())
        print(msg, flush=True)


def _cohen(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a.tolist()) | set(b.tolist()))
    po = float((a == b).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def calibrate_judge() -> None:
    from taxorec.human_eval import correctness_table, integrity_report, load_key, load_responses
    from taxorec.llm_judge import judge_intrusion, judge_relation
    cl = client()
    res = {"model": MODEL, "git": git_info("."), "datasets": {}}
    for ds in DATASETS:
        L = Layout(load_config(f"configs/{ds}.yaml"))
        key = load_key(L.human / "batch" / "KEY_DO_NOT_SHARE.json")
        out = {}
        for task in ("relation", "intrusion"):
            items = key[task]
            llm = {}
            for it in items:
                if task == "relation":
                    llm[it["item_id"]] = judge_relation(cl, it["child_terms"], it["parent_terms"])
                else:
                    pick = judge_intrusion(cl, it["terms"])
                    llm[it["item_id"]] = None if pick is None else int(pick == it["intruder_index"])
            files = sorted((L.human / "responses").glob(f"*_{task}.csv"))
            long = load_responses([str(f) for f in files], task)
            excluded = integrity_report(long, task, key)["failed_attention"]
            table = correctness_table(long, task, key, exclude=excluded)
            # human "answer" for relation = said yes (correct means yes for non-check items)
            per_item = table.groupby("item_id")["correct"].mean()
            ids = [i for i in per_item.index if llm.get(i) is not None]
            human_major = (per_item[ids] > 0.5).astype(int).to_numpy()
            llm_v = np.array([llm[i] for i in ids])
            ann = sorted(table["annotator_id"].unique())
            wide = table.pivot_table(index="item_id", columns="annotator_id", values="correct").loc[ids]
            pair_k = [_cohen(wide[a].to_numpy(), wide[b].to_numpy())
                      for a, b in itertools.combinations(ann, 2) if wide[[a, b]].notna().all().all()]
            llm_vs_ann = [_cohen(llm_v, wide[a].to_numpy()) for a in ann if wide[a].notna().all()]
            meth = {}
            for m, g in table.groupby("method"):
                mi = [i for i in g["item_id"].unique() if llm.get(i) is not None]
                meth[m] = {"human_vote": float(g["correct"].mean()),
                           "human_majority": float((per_item[mi] > 0.5).mean()),
                           "llm": float(np.mean([llm[i] for i in mi])), "n_items": len(mi)}
            checks = [it for it in items if it.get("is_check")]
            chk = [llm.get(it["item_id"]) for it in checks]
            out[task] = {"n_items": len(ids), "llm_missing": sum(v is None for v in llm.values()),
                         "agreement_with_majority": float((human_major == llm_v).mean()),
                         "kappa_llm_vs_majority": _cohen(human_major, llm_v),
                         "kappa_llm_vs_each_annotator_mean": float(np.nanmean(llm_vs_ann)),
                         "kappa_annotator_pairs_mean": float(np.nanmean(pair_k)),
                         "kappa_annotator_pairs_range": [float(np.nanmin(pair_k)), float(np.nanmax(pair_k))],
                         "attention_checks_llm": chk, "by_method": meth,
                         "llm_answers": llm}
            print(f"{ds} {task}: n={len(ids)} agree={out[task]['agreement_with_majority']:.3f} "
                  f"kappa(maj)={out[task]['kappa_llm_vs_majority']:.3f} kappa(llm,ann)={out[task]['kappa_llm_vs_each_annotator_mean']:.3f} "
                  f"kappa(ann,ann)={out[task]['kappa_annotator_pairs_mean']:.3f} checks={chk} "
                  + " ".join(f"{m}: human {v['human_vote']:.3f} llm {v['llm']:.3f}" for m, v in meth.items()),
                  flush=True)
        res["datasets"][ds] = out
    res["llm_stats"] = cl.stats()
    write_json(Path("outputs/_exploratory/llm_judge_calibration.json"), res)
    print(cl.stats())


def judge_dblp() -> None:
    from taxorec.llm_judge import judge_relation, relation_items
    cfg = load_config("configs/dblp.yaml")
    L = Layout(cfg)
    splits = corpus_splits(cfg, D.Corpus.load(L.corpus))
    cl = client()
    trees = {}
    for s in [42, 0, 1, 2, 3]:
        trees[f"taxogen@seed{s}"] = (L.out / "taxonomies" / "seeds" / f"taxogen@seed{s}.json", "build")
        trees[f"improved@seed{s}"] = (L.out / "taxonomies" / "seeds" / f"improved@seed{s}.json", "build")
        trees[f"llm_topdown@seed{s}"] = (L.out / "taxonomies" / "amendment" / f"llm_topdown@seed{s}.json", "build")
    for s in [42, 0, 1]:
        trees[f"taxogen_paper@seed{s}"] = (L.out / "taxonomies" / "amendment" / f"taxogen_paper@seed{s}.json", "build")
    # the tuning grid of TaxoGen, built on train (seed 42)
    tuning = json.loads((L.tuning / "taxogen.json").read_text(encoding="utf-8"))
    res = {"model": MODEL, "git": git_info("."), "trees": {}}
    for name, (path, on) in trees.items():
        if not path.exists():
            print(f"skip {name}: {path} missing")
            continue
        tax = Taxonomy.load(path)
        res["trees"][name] = _judge_tree(cl, tax, splits[on], judge_relation, relation_items)
        print(name, {k: v for k, v in res["trees"][name].items() if k != "items"}, flush=True)
    res["tuning_rows"] = tuning.get("rows", [])
    _judge_tuning_grid(cl, L, splits["train"], res, judge_relation, relation_items)
    res["llm_stats"] = cl.stats()
    write_json(Path("outputs/_exploratory/llm_judge_dblp.json"), res)


def _judge_tree(cl, tax, corpus, judge_relation, relation_items, matched: int | None = None) -> dict:
    t = tax.prune_to_size(matched) if matched else tax
    items = relation_items(t, corpus)
    ans = [judge_relation(cl, it["child_terms"], it["parent_terms"]) for it in items]
    ok = [a for a in ans if a is not None]
    by_level = {}
    for it, a in zip(items, ans):
        if a is not None:
            by_level.setdefault(it["level"], []).append(a)
    return {"n_nodes": t.size, "n_edges": len(items), "accuracy": float(np.mean(ok)) if ok else None,
            "by_level": {k: float(np.mean(v)) for k, v in sorted(by_level.items())},
            "items": [{**it, "llm": a} for it, a in zip(items, ans)]}


def _judge_tuning_grid(cl, L, train, res, judge_relation, relation_items) -> None:
    """The 12 TaxoGen tuning runs (built on train, seed 42), from their original run folders."""
    from taxorec.models.taxogen import convert
    res["tuning_grid"] = {}
    for run in sorted((L.out / "taxogen_original").glob("data-*/run-*-seed42")):
        params = json.loads((run / "params.json").read_text(encoding="utf-8"))
        if not (run / "taxonomy.txt").exists():
            continue
        tax = convert(run / "tree", run / "taxonomy.txt")
        if tax.params.get("source") is None:
            continue
        # tuning runs are the ones on the train documents: their data folder is not the build one
        on_train = run.parent.name != _build_data_dir(L)
        if not on_train:
            continue
        name = f"K{params['n_cluster']}_d{params['filter_thre']}"
        res["tuning_grid"][name] = _judge_tree(cl, tax, train, judge_relation, relation_items)
        print("tuning", name, {k: v for k, v in res["tuning_grid"][name].items() if k != "items"}, flush=True)


def _build_data_dir(L) -> str:
    raw = json.loads((L.out / "taxonomies" / "seeds" / "taxogen@seed42.json").read_text(encoding="utf-8"))
    return Path(raw["params"]["run_dir"]).parent.name


MAIN_METHODS = ["improved", "taxogen", "sbert_kmeans", "hclus", "hlda"]
SEEDS = [42, 0, 1, 2, 3]
PAPER_SEEDS = [42, 0, 1]
DOC_ASSIGNING = {"improved", "llm_topdown"}     # besides original TaxoGen, read from its run folder


def _expected_trees(L, ds) -> dict[str, Path]:
    out = {f"{m}@seed{s}": L.out / "taxonomies" / "seeds" / f"{m}@seed{s}.json" for m in MAIN_METHODS for s in SEEDS}
    out.update({f"llm_topdown@seed{s}": L.out / "taxonomies" / "amendment" / f"llm_topdown@seed{s}.json"
                for s in SEEDS})
    if ds == "dblp":
        out.update({f"taxogen_paper@seed{s}": L.out / "taxonomies" / "amendment" / f"taxogen_paper@seed{s}.json"
                    for s in PAPER_SEEDS})
    return out


def _pair_stats(corpus, ids, eps=1e-12):
    from itertools import combinations
    b = (corpus.term_doc[:, ids] > 0).astype(np.float64)
    co = (b.T @ b).toarray()
    n = corpus.n_docs
    p = np.diag(co) / n
    zero, smooth = 0, []
    for i, j in combinations(range(len(ids)), 2):
        pij = co[i, j] / n
        zero += int(pij == 0 or p[i] == 0 or p[j] == 0)
        if p[i] > 0 and p[j] > 0:
            smooth.append(np.log((pij + eps) / (p[i] * p[j])) / -np.log(pij + eps))
    n_pairs = len(ids) * (len(ids) - 1) // 2
    return zero / n_pairs, (float(np.mean(smooth)) if smooth else float("nan"))


def _new_metrics(test, build, tax, raw) -> dict:
    """The metrics of this step beyond eval-taxonomy's."""
    zero, smooth = [], []
    for node in tax.non_root():
        ids = test.ids(node.terms[:10])
        if len(ids) >= 2:
            z, s = _pair_stats(test, ids)
            zero.append(z)
            smooth.append(s)
    lvl1 = tax.children("root")

    def cov(terms):
        ids = test.ids(sorted(set(terms)))
        return len(test.docs_with_any(ids)) / test.n_docs if len(ids) else 0.0

    out = {"zero_pairs": float(np.mean(zero)) if zero else None,
           "npmi_eps": float(np.nanmean(smooth)) if smooth else None,
           "doc_coverage_top10": cov([t for n in lvl1 for t in n.terms[:10]])}
    run_root = (raw.get("params") or {}).get("root")
    if run_root:                                    # original TaxoGen: full node sets from its run folder
        root, terms, docs = Path(run_root), [], 0
        for n in lvl1:
            folder = root / n.terms[0]
            if (folder / "seed_keywords.txt").exists():
                terms += [ln.split("\t")[0].strip() for ln in
                          (folder / "seed_keywords.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
            if (folder / "doc_ids.txt").exists():
                docs += sum(1 for ln in (folder / "doc_ids.txt").read_text(encoding="utf-8").splitlines()
                            if ln.strip())
        out.update({"doc_coverage_full": cov(terms), "doc_assigned": docs / build.n_docs})
    elif tax.method != "hlda":
        out["doc_coverage_full"] = cov([t for n in lvl1 for t in n.terms])
        # only builders that split the documents assign them; sbert_kmeans and
        # hclus split the terms, and their n_docs counts overlapping documents
        if tax.method in DOC_ASSIGNING and all(n.n_docs for n in lvl1):
            out["doc_assigned"] = sum(n.n_docs for n in lvl1) / build.n_docs
    return out


def evaluate_amendment() -> None:
    from taxorec.pipelines import _flat_metrics, _open_test
    from taxorec.taxonomy.evaluate import evaluate_intrinsic
    plan = {}
    for ds in DATASETS:
        L = Layout(load_config(f"configs/{ds}.yaml"))
        trees = _expected_trees(L, ds)
        missing = [k for k, p in trees.items() if not p.exists()]
        if missing:
            raise SystemExit(f"{ds}: not every taxonomy of the amendment exists yet ({missing}); "
                             "the single test read waits for all of them")
        plan[ds] = trees
    for ds, trees in plan.items():
        cfg = load_config(f"configs/{ds}.yaml")
        L = Layout(cfg)
        splits = corpus_splits(cfg, D.Corpus.load(L.corpus))
        _open_test(cfg, "amendment-1")
        test, build = splits["test"], splits["build"]
        loaded = {k: (Taxonomy.load(p), json.loads(p.read_text(encoding="utf-8"))) for k, p in trees.items()}
        rows = {}
        for name, (tax, raw) in loaded.items():
            rows[name] = {"n_nodes": tax.size, **_flat_metrics(evaluate_intrinsic(test, tax, 10)),
                          **_new_metrics(test, build, tax, raw)}
            print(f"[amendment-1] {ds} {name}: {rows[name]}", flush=True)
        pairs = {}
        new = ["llm_topdown"] + (["taxogen_paper"] if ds == "dblp" else [])
        for m in new:
            for ref in ("improved", "taxogen"):
                for s in (PAPER_SEEDS if m == "taxogen_paper" else SEEDS):
                    a, _ = loaded[f"{m}@seed{s}"]
                    b, _ = loaded[f"{ref}@seed{s}"]
                    n = min(a.size, b.size)
                    pairs[f"{m}|{ref}|seed{s}"] = {
                        "n": n, m: _flat_metrics(evaluate_intrinsic(test, a.prune_to_size(n), 10)),
                        ref: _flat_metrics(evaluate_intrinsic(test, b.prune_to_size(n), 10))}
        write_json(L.eval / "amendment1.json", {"amendment": "amendment-1", "git": git_info("."),
                                                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                "full_size": rows, "pairwise_matched": pairs})
        print(f"[amendment-1] {ds}: written {L.eval / 'amendment1.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build-llm", "calibrate-judge", "judge-dblp", "eval"])
    ap.add_argument("dataset", nargs="?")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3])
    ap.add_argument("--on", choices=["train", "build"], default="build")
    a = ap.parse_args()
    if a.step == "build-llm":
        build_llm(a.dataset, a.seeds, a.on)
    elif a.step == "calibrate-judge":
        calibrate_judge()
    elif a.step == "judge-dblp":
        judge_dblp()
    else:
        evaluate_amendment()


if __name__ == "__main__":
    main()
