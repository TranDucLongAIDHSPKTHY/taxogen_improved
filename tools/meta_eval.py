"""Second study: automatic measures of parent-child relations against the
human judgments (plan: docs/META_EVAL_PLAN.md; measures: taxorec/meta_eval.py).

    python tools/meta_eval.py dev
        DBLP and Fashion, the development corpora of this study
    python tools/meta_eval.py confirm
        the single run that reads the Baby judgments for this study: the
        primary tests on Baby and every secondary analysis on the three
        corpora. It refuses to run on uncommitted code, on a commit that is
        not on origin/main, or a second time. The run is recorded in
        outputs/baby_products/eval/meta_eval_access.json before any number is
        computed. --force is for debugging only, never for numbers in a paper.

Writes outputs/_meta_eval/<stage>.json and <stage>.md. Run from the repository
root. Nothing here reads test documents or calls an LLM.
"""
from __future__ import annotations

import argparse
import glob
import subprocess
import time
from pathlib import Path

import numpy as np

from taxorec import data as D
from taxorec.common import ensure_dir, git_info, load_config, read_json, write_json
from taxorec.human_eval import (correctness_table, integrity_report, load_key, load_responses, sha256_file,
                                validate_responses)
from taxorec.meta_eval import (CONTROLS, LABELS, MEASURES, SMALLEST_RHO_OF_INTEREST, Judged, combined_score,
                               describe, item_measures, primary_tests, split_half_ceiling, system_level)
from taxorec.pipelines import Layout, corpus_splits, get_encoder
from taxorec.taxonomy.evaluate import npmi
from taxorec.taxonomy.tree import Taxonomy

DEV = ["dblp", "amazon_fashion"]
HELD_OUT = "baby_products"
N_BOOT = 10000
SEED = 2026
TOP_K = 10                      # node terms behind the main NPMI metric (evaluation.top_k)
OUT = Path("outputs/_meta_eval")
ACCESS = Path(f"outputs/{HELD_OUT}/eval/meta_eval_access.json")
INTRUSION_MEASURES = ["shown_npmi", "node_npmi"]
ALL = MEASURES + CONTROLS
NAMES = {"dblp": "DBLP", "amazon_fashion": "Fashion", "baby_products": "Baby"}


def _frozen(cfg: dict):
    """Answer key, frozen folder and its manifest, checked against the freeze."""
    L = Layout(cfg)
    key_path = L.human / "batch" / "KEY_DO_NOT_SHARE.json"
    pointer = read_json(L.frozen_pointer)
    if sha256_file(key_path) != pointer["key_sha256"]:
        raise RuntimeError(f"{cfg['dataset']}: the answer key differs from the frozen one")
    fdir = Path(str(pointer["frozen_dir"]).replace("\\", "/"))
    manifest = {f["file"]: f["sha256"] for f in read_json(fdir / "manifest.json")["files"]}
    return L, load_key(key_path), fdir, manifest


def _taxonomy(fdir: Path, manifest: dict, method: str) -> Taxonomy:
    path = fdir / f"taxonomy_{method}.json"
    if sha256_file(path) != manifest.get(path.name):
        raise RuntimeError(f"{path} differs from the frozen manifest")
    return Taxonomy.load(path)


def _votes(L, key: dict, task: str):
    """Non-check items in key order, annotators kept after the attention
    checks (exactly as in analyze-human-eval) and the items x annotators votes."""
    files = sorted(glob.glob(str(L.human / "responses" / f"*_{task}.csv")))
    if not files:
        raise FileNotFoundError(f"no {task} responses in {L.human / 'responses'}")
    long = load_responses(files, task)
    issues = validate_responses(long, task, [it["item_id"] for it in key[task]])
    integ = integrity_report(long, task, key)
    if not integ["ok"]:
        raise RuntimeError(f"integrity check failed: {integ['flags']}")
    table = correctness_table(long, task, key, exclude=integ["failed_attention"])
    items = [it for it in key[task] if not it["is_check"]]
    annotators = sorted(table["annotator_id"].unique())
    wide = table.pivot_table(index="item_id", columns="annotator_id", values="correct", aggfunc="first")
    votes = wide.reindex(index=[it["item_id"] for it in items], columns=annotators).to_numpy(dtype=float)
    info = {"response_files": [Path(f).name for f in files], "excluded_annotators": sorted(integ["failed_attention"]),
            "validation_issues": issues, "integrity_flags": integ["flags"],
            "n_items": len(items), "n_annotators": len(annotators), "n_votes": int(np.isfinite(votes).sum())}
    return items, annotators, votes, info


def load_relation(ds: str):
    cfg = load_config(f"configs/{ds}.yaml")
    if cfg["evaluation"].get("top_k", 10) != TOP_K:
        raise RuntimeError("evaluation.top_k differs from the plan (10)")
    L, key, fdir, manifest = _frozen(cfg)
    items, annotators, votes, info = _votes(L, key, "relation")
    corpus = corpus_splits(cfg, D.Corpus.load(L.corpus))["build"]
    encoder = get_encoder(cfg, "sbert")
    taxes = {m: _taxonomy(fdir, manifest, m) for m in sorted({it["method"] for it in items})}
    values = {m: [] for m in ALL if m != "combined"}
    missing = 0
    for it in items:
        node = taxes[it["method"]].nodes[it["node_id"]]
        vals, miss = item_measures(corpus, encoder, it["child_terms"], it["parent_terms"], node.terms, top_k=TOP_K)
        missing += miss
        for k, v in vals.items():
            values[k].append(v)
    measures = {k: np.asarray(v, dtype=float) for k, v in values.items()}
    measures["combined"] = combined_score(measures)
    judged = Judged(ds, [it["item_id"] for it in items], np.array([it["method"] for it in items]),
                    np.array([it["level"] for it in items]), votes, annotators, measures)
    info.update({"missing_terms": missing, "n_build_docs": int(corpus.n_docs), "frozen_dir": str(fdir),
                 "undefined": {m: int(np.sum(~np.isfinite(v))) for m, v in measures.items()},
                 "items": [{"item_id": it["item_id"], "builder": it["method"], "level": it["level"],
                            "human": float(t), **{m: float(measures[m][i]) for m in ALL}}
                           for i, (it, t) in enumerate(zip(items, judged.target()))]})
    return judged, info


def load_intrusion(ds: str):
    cfg = load_config(f"configs/{ds}.yaml")
    L, key, fdir, manifest = _frozen(cfg)
    items, annotators, votes, info = _votes(L, key, "intrusion")
    corpus = corpus_splits(cfg, D.Corpus.load(L.corpus))["build"]
    taxes = {m: _taxonomy(fdir, manifest, m) for m in sorted({it["method"] for it in items})}
    shown = [npmi(corpus, corpus.ids([t for t in it["terms"] if t != it["intruder"]])) for it in items]
    node = [npmi(corpus, corpus.ids(taxes[it["method"]].nodes[it["node_id"]].terms[:TOP_K])) for it in items]
    judged = Judged(ds, [it["item_id"] for it in items], np.array([it["method"] for it in items]),
                    np.array([it["level"] for it in items]), votes, annotators,
                    {"shown_npmi": np.asarray(shown, dtype=float), "node_npmi": np.asarray(node, dtype=float)})
    acc = judged.target()
    info.update({"mean_accuracy": float(np.mean(acc)), "share_items_all_correct": float(np.mean(acc == 1))})
    return judged, info


def _require_public_commit() -> dict:
    git = git_info(".")
    if not git.get("commit") or git.get("dirty"):
        raise RuntimeError("commit every change before the confirmatory run")
    subprocess.run(["git", "fetch", "--quiet", "origin", "main"], check=True)
    if subprocess.run(["git", "merge-base", "--is-ancestor", "HEAD", "origin/main"]).returncode != 0:
        raise RuntimeError("push this commit to origin/main first: the plan must be public before the "
                           "Baby judgments are read")
    return git


def _record_access(git: dict, force: bool) -> None:
    """Written before any number is computed, so an interrupted run counts too."""
    log = read_json(ACCESS) if ACCESS.exists() else {}
    if "confirm" in log and not force:
        raise RuntimeError(f"the confirmatory run already read the Baby judgments ({log['confirm']['time']}, "
                           f"commit {log['confirm']['git'].get('commit')}); it is not repeated")
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    log.setdefault("history", []).append({"step": "confirm", "time": now, "git": git, "forced": bool(force)})
    log.setdefault("confirm", {"time": now, "git": git, "forced": bool(force)})
    ensure_dir(ACCESS.parent)
    write_json(ACCESS, log)


def analyse(stage: str, names: list, primary: str | None, git: dict) -> dict:
    rel = {ds: load_relation(ds) for ds in names}
    intr = {ds: load_intrusion(ds) for ds in names}
    judged = [rel[ds][0] for ds in names]
    res = {"stage": stage, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git, "n_boot": N_BOOT,
           "seed": SEED, "corpora": {ds: rel[ds][1] for ds in names},
           "intrusion_corpora": {ds: intr[ds][1] for ds in names}}
    if primary:
        res["primary"] = primary_tests(rel[primary][0], n_boot=N_BOOT, seed=SEED)
    res["secondary"] = describe(judged, ALL, N_BOOT, SEED)
    res["noise_ceiling"] = {j.name: split_half_ceiling(j) for j in judged}
    if "pooled" in res["secondary"]:
        hi = res["secondary"]["pooled"]["node_npmi"]["rho_ci95"][1]
        res["node_npmi_check"] = {"pooled_ci95_high": hi, "smallest_rho_of_interest": SMALLEST_RHO_OF_INTEREST,
                                  "no_useful_agreement": bool(hi < SMALLEST_RHO_OF_INTEREST)}
    builders = sorted(set(np.concatenate([j.builder for j in judged])))
    res["within_builder"] = {b: describe([j.subset(j.builder == b) for j in judged], ALL, N_BOOT, SEED + 200)
                             for b in builders}
    levels = sorted(set(int(x) for j in judged for x in j.level))
    res["within_level"] = {str(lv): describe([j.subset(j.level == lv) for j in judged if np.sum(j.level == lv) >= 5],
                                             ALL, N_BOOT, SEED + 300) for lv in levels}
    res["system_level"] = {j.name: system_level(j, MEASURES) for j in judged}
    res["intrusion"] = describe([intr[ds][0] for ds in names], INTRUSION_MEASURES, N_BOOT, SEED + 400)
    return res


def _f(x, nd=2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _ci(ci) -> str:
    return f"[{_f(ci[0])}, {_f(ci[1])}]"


def report(res: dict) -> str:
    names = list(res["corpora"])
    lines = [f"# Automatic measures against human relation judgments: `{res['stage']}` run",
             "",
             f"Run {res['time']}, commit `{res['git'].get('commit')}` (dirty: {res['git'].get('dirty')}). "
             f"Two-way bootstrap, {res['n_boot']} replicates, seed {res['seed']}. Spearman rho with the share "
             "of annotators who judged the relation valid. Build documents only; no test documents; no LLM.",
             "", "| corpus | relation items | annotators | excluded | build documents |", "|---|---|---|---|---|"]
    for ds in names:
        c = res["corpora"][ds]
        lines.append(f"| {NAMES[ds]} | {c['n_items']} | {c['n_annotators']} | "
                     f"{', '.join(c['excluded_annotators']) or 'none'} | {c['n_build_docs']:,} |")
    if "primary" in res:
        p = res["primary"]
        lines += ["", f"## Primary tests ({NAMES[p['corpus']]}, {p['n_items']} items, {p['n_annotators']} "
                      "annotators; one-sided, Holm over H1-H4)", "",
                  "| | statistic | estimate | 95% CI | p (one-sided) | p (Holm) | conclusion |",
                  "|---|---|---|---|---|---|---|"]
        for t in p["tests"]:
            lines.append(f"| {t['hypothesis']} | {t['statistic']} | {_f(t['estimate'])} | {_ci(t['ci95'])} | "
                         f"{t['p_one_sided']:.4f} | {t['p_holm']:.4f} | {t['conclusion']} |")
    sec = res["secondary"]
    head = " | ".join(NAMES[ds] for ds in names)
    lines += ["", "## Spearman rho per corpus [95% CI]" + (" and pooled (Fisher z)" if "pooled" in sec else ""), "",
              f"| measure | {head}" + (" | pooled |" if "pooled" in sec else " |"),
              "|---|" + "---|" * (len(names) + ("pooled" in sec))]
    for m in ALL:
        if m == CONTROLS[0]:
            lines.append("| *controls and robustness* |" + " |" * (len(names) + ("pooled" in sec)))
        cells = [f"{_f(sec['per_corpus'][ds][m]['rho'])} {_ci(sec['per_corpus'][ds][m]['rho_ci95'])}" for ds in names]
        if "pooled" in sec:
            cells.append(f"{_f(sec['pooled'][m]['rho'])} {_ci(sec['pooled'][m]['rho_ci95'])}")
        lines.append(f"| {LABELS[m]} | " + " | ".join(cells) + " |")
    lines += ["", "Noise ceiling (split-half reliability of the target, Spearman-Brown; ceiling = its square root):",
              "", "| corpus | annotators | splits | split-half rho | reliability | ceiling |", "|---|---|---|---|---|---|"]
    for ds in names:
        c = res["noise_ceiling"][ds]
        lines.append(f"| {NAMES[ds]} | {c['n_annotators']} | {c['n_splits']} | {_f(c['split_half_rho'])} | "
                     f"{_f(c['reliability'])} | {_f(c['ceiling'])} |")
    if "node_npmi_check" in res:
        c = res["node_npmi_check"]
        lines += ["", f"Node NPMI: pooled 95% CI upper bound {_f(c['pooled_ci95_high'])}; "
                      f"\"no useful agreement\" requires it below {c['smallest_rho_of_interest']:.2f}: "
                      f"{'met' if c['no_useful_agreement'] else 'not met'}."]
    lines += ["", "## AUC for the majority label [95% CI]", "", f"| measure | {head} |", "|---|" + "---|" * len(names)]
    for m in MEASURES:
        lines.append(f"| {LABELS[m]} | " + " | ".join(
            f"{_f(sec['per_corpus'][ds][m]['auc'])} {_ci(sec['per_corpus'][ds][m]['auc_ci95'])}" for ds in names) + " |")
    for title, block in (("within builder", res["within_builder"]), ("within level", res["within_level"])):
        keys = list(block)
        lines += ["", f"## Spearman rho {title} (pooled over corpora when there are several)", "",
                  "| measure | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        for m in ALL:
            cells = []
            for k in keys:
                d = block[k]
                r = d["pooled"][m] if "pooled" in d else next(iter(d["per_corpus"].values()))[m]
                cells.append(f"{_f(r['rho'])} {_ci(r['rho_ci95'])} (n={r['n']})")
            lines.append(f"| {LABELS[m]} | " + " | ".join(cells) + " |")
    lines += ["", "## System level: improved minus TaxoGen over the judged items", "",
              f"| | {head} |", "|---|" + "---|" * len(names),
              "| people (share valid) | " + " | ".join(f"{res['system_level'][ds]['human']:+.3f}" for ds in names) + " |"]
    for m in MEASURES:
        lines.append(f"| {LABELS[m]} | " + " | ".join(
            f"{res['system_level'][ds][m]['difference']:+.3f} "
            f"({'same sign' if res['system_level'][ds][m]['same_sign_as_people'] else 'opposite'})" for ds in names) + " |")
    ins = res["intrusion"]
    lines += ["", "## Intrusion (descriptive): item accuracy against node NPMI", "",
              "| corpus | items | mean accuracy | items all correct | rho, shown terms | rho, node top 10 |",
              "|---|---|---|---|---|---|"]
    for ds in names:
        c, d = res["intrusion_corpora"][ds], ins["per_corpus"][ds]
        lines.append(f"| {NAMES[ds]} | {c['n_items']} | {c['mean_accuracy']:.3f} | {c['share_items_all_correct']:.2f} | "
                     f"{_f(d['shown_npmi']['rho'])} {_ci(d['shown_npmi']['rho_ci95'])} | "
                     f"{_f(d['node_npmi']['rho'])} {_ci(d['node_npmi']['rho_ci95'])} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["dev", "confirm"])
    ap.add_argument("--force", action="store_true", help="debugging only; logged")
    args = ap.parse_args()
    if args.stage == "dev":
        res = analyse("dev", DEV, None, git_info("."))
    else:
        git = git_info(".") if args.force else _require_public_commit()
        _record_access(git, args.force)
        res = analyse("confirm", [HELD_OUT] + DEV, HELD_OUT, git)
        res["forced"] = bool(args.force)
    ensure_dir(OUT)
    write_json(OUT / f"{args.stage}.json", res)
    (OUT / f"{args.stage}.md").write_text(report(res), encoding="utf-8")
    print(report(res))


if __name__ == "__main__":
    main()
