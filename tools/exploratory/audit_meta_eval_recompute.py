"""AUDIT (post hoc, written after the single confirmatory run of
tools/meta_eval.py): does every number of the second study reproduce?

The confirmatory stage is not run again (it refuses to, and its access record
is not touched). Instead this script

  1. recomputes, with code independent of taxorec.meta_eval (scipy, sklearn
     and short formulas written here), the point estimates of confirm.json
     from the response files and the per-relation measure values: the human
     score of every relation, Spearman rho, AUC, the Fisher-pooled rho, the
     system-level differences, the split-half reliability, Fleiss' kappa, and
     the agreement of the earlier LLM judge with the majority;
  2. repeats the whole computation of the confirmatory run with the same
     functions and seeds (tools/meta_eval.analyse: measures from the build
     documents, frozen keys and frozen taxonomies, both bootstraps, the
     primary tests, every secondary analysis) and compares every field with
     confirm.json.

It reads the Baby judgments. The read is recorded first in
outputs/baby_products/eval/exploratory_access.json. Nothing reads test
documents or calls an LLM. Writes outputs/_exploratory/meta_eval_audit.json
and META_EVAL_AUDIT.md, and refuses to overwrite them.

usage: python tools/exploratory/audit_meta_eval_recompute.py
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import meta_eval as ME  # noqa: E402  tools/meta_eval.py, the runner of the study

from taxorec.common import ensure_dir, git_info, load_config, read_json, write_json  # noqa: E402

CONFIRM = Path("outputs/_meta_eval/confirm.json")
LLM = Path("outputs/_exploratory/llm_judge_calibration.json")
OUT_JSON = Path("outputs/_exploratory/meta_eval_audit.json")
OUT_MD = Path("outputs/_exploratory/META_EVAL_AUDIT.md")
ACCESS = Path("outputs/baby_products/eval/exploratory_access.json")
CORPORA = [ME.HELD_OUT] + ME.DEV
SKIP = {"time", "git", "stage", "forced"}   # fields that describe the run, not a result


def record_access(git: dict) -> None:
    log = read_json(ACCESS) if ACCESS.exists() else {}
    log.setdefault("history", []).append({"step": "audit_meta_eval_recompute", "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                          "git": git, "reads": "relation and intrusion judgments"})
    ensure_dir(ACCESS.parent)
    write_json(ACCESS, log)


def fleiss_kappa(votes: np.ndarray) -> float:
    """Fleiss' kappa for binary votes (items x raters, complete)."""
    n = votes.shape[1]
    yes = votes.sum(axis=1)
    counts = np.stack([yes, n - yes], axis=1)
    p_item = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))
    p_cat = counts.sum(axis=0) / counts.sum()
    pe = float((p_cat ** 2).sum())
    return float((p_item.mean() - pe) / (1 - pe))


def split_half(votes: np.ndarray) -> dict:
    n = votes.shape[1]
    rhos = []
    for half in itertools.combinations(range(n), n // 2):
        rest = [k for k in range(n) if k not in half]
        rhos.append(spearmanr(votes[:, list(half)].mean(axis=1), votes[:, rest].mean(axis=1)).correlation)
    r = float(np.mean(rhos))
    rel = 2 * r / (1 + r)
    return {"split_half_rho": r, "reliability": rel, "ceiling": math.sqrt(rel), "n_splits": len(rhos)}


def independent(confirm: dict) -> dict:
    """Part 1: point estimates from the response files and confirm.json's
    per-relation measure values, with code independent of taxorec.meta_eval."""
    out, rho_by = {}, {}
    llm = read_json(LLM)["datasets"] if LLM.exists() else {}
    for ds in CORPORA:
        cfg = load_config(f"configs/{ds}.yaml")
        L, key, _, _ = ME._frozen(cfg)
        items, annotators, votes, info = ME._votes(L, key, "relation")
        human = np.nanmean(votes, axis=1)
        conf_items = {it["item_id"]: it for it in confirm["corpora"][ds]["items"]}
        ids = [it["item_id"] for it in items]
        stored = np.array([conf_items[i]["human"] for i in ids])
        builder = np.array([conf_items[i]["builder"] for i in ids])
        row = {"n_items": len(ids), "n_annotators": len(annotators), "n_votes": int(np.isfinite(votes).sum()),
               "excluded": info["excluded_annotators"],
               "human_max_abs_diff": float(np.max(np.abs(human - stored))),
               "fleiss_kappa": fleiss_kappa(votes) if np.isfinite(votes).all() else None,
               "split_half": split_half(votes), "measures": {}}
        majority = human > 0.5
        for m in ME.ALL:
            x = np.array([conf_items[i][m] for i in ids], dtype=float)
            rho = spearmanr(x, human).correlation
            auc = roc_auc_score(majority, x) if m in ME.MEASURES else None
            diff = float(x[builder == "improved"].mean() - x[builder == "taxogen"].mean()) if m in ME.MEASURES else None
            row["measures"][m] = {"rho": float(rho), "auc": None if auc is None else float(auc), "difference": diff}
            rho_by.setdefault(m, []).append((float(rho), len(ids)))
        row["human_difference"] = float(human[builder == "improved"].mean() - human[builder == "taxogen"].mean())
        if ds in llm:
            ans = llm[ds]["relation"]["llm_answers"]
            lab = np.array([int(ans[i]) for i in ids])
            row["llm"] = {"n_yes": int(lab.sum()), "n_items": len(ids),
                          "kappa_with_majority": float(cohen_kappa_score(majority.astype(int), lab))}
        out[ds] = row
    pooled = {}
    for m, pairs in rho_by.items():
        w = np.array([n - 3 for _, n in pairs], dtype=float)
        z = np.arctanh(np.clip([r for r, _ in pairs], -0.999999, 0.999999))
        pooled[m] = float(np.tanh((w * z).sum() / w.sum()))
    return {"per_corpus": out, "pooled_rho": pooled}


def compare(a, b, path: str, acc: dict) -> None:
    """Every leaf of the recomputed result against confirm.json."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in SKIP:
                continue
            if k not in a or k not in b:
                acc["missing"].append(f"{path}.{k}")
                continue
            compare(a[k], b[k], f"{path}.{k}", acc)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            acc["missing"].append(f"{path} (length {len(a)} vs {len(b)})")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]", acc)
    else:
        acc["n"] += 1
        same = a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
        if same:
            acc["identical"] += 1
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            acc["max_abs_diff"] = max(acc["max_abs_diff"], abs(a - b))
            acc["differences"].append([path, a, b])
        else:
            acc["differences"].append([path, a, b])


def check_independent(ind: dict, confirm: dict) -> list:
    """Largest gaps between part 1 and confirm.json, one row per quantity."""
    rows = []
    sec = confirm["secondary"]
    for ds, r in ind["per_corpus"].items():
        c = confirm["corpora"][ds]
        rows.append([ds, "human score per relation", 0.0, r["human_max_abs_diff"]])
        rows.append([ds, "relations / annotators / votes", f"{c['n_items']}/{c['n_annotators']}/{c['n_votes']}",
                     f"{r['n_items']}/{r['n_annotators']}/{r['n_votes']}"])
        for m, v in r["measures"].items():
            rows.append([ds, f"rho {m}", sec["per_corpus"][ds][m]["rho"], v["rho"]])
            if v["auc"] is not None:
                rows.append([ds, f"auc {m}", sec["per_corpus"][ds][m]["auc"], v["auc"]])
            if v["difference"] is not None:
                rows.append([ds, f"system difference {m}", confirm["system_level"][ds][m]["difference"], v["difference"]])
        rows.append([ds, "system difference human", confirm["system_level"][ds]["human"], r["human_difference"]])
        nc = confirm["noise_ceiling"][ds]
        for k in ("split_half_rho", "reliability", "ceiling"):
            rows.append([ds, k, nc[k], r["split_half"][k]])
        rel = Path(f"outputs/{ds}/human_eval/results_relation.json")
        if rel.exists() and r["fleiss_kappa"] is not None:
            rows.append([ds, "Fleiss kappa (results_relation.json)", read_json(rel).get("fleiss_kappa"), r["fleiss_kappa"]])
        if "llm" in r:
            cal = read_json(LLM)["datasets"][ds]["relation"]["kappa_llm_vs_majority"]
            rows.append([ds, "LLM kappa with majority (calibration file)", cal, r["llm"]["kappa_with_majority"]])
            rows.append([ds, "LLM 'yes' answers on relations", "-", r["llm"]["n_yes"]])
    for m, v in ind["pooled_rho"].items():
        rows.append(["pooled", f"rho {m}", sec["pooled"][m]["rho"], v])
    return rows


def main() -> None:
    if OUT_JSON.exists() or OUT_MD.exists():
        sys.exit(f"{OUT_JSON} or {OUT_MD} exists; move it away first")
    git = git_info(".")
    record_access(git)
    confirm = read_json(CONFIRM)
    t0 = time.time()
    ind = independent(confirm)
    rows = check_independent(ind, confirm)
    t1 = time.time()
    res = ME.analyse("audit", CORPORA, ME.HELD_OUT, git)
    t2 = time.time()
    acc = {"n": 0, "identical": 0, "max_abs_diff": 0.0, "differences": [], "missing": []}
    compare(res, confirm, "confirm", acc)
    numeric_gaps = [abs(a - b) for _, _, a, b in rows if isinstance(a, (int, float)) and isinstance(b, (int, float))]
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git, "confirm_run": {"time": confirm["time"], "git": confirm["git"]},
           "independent": ind, "independent_vs_confirm": rows,
           "independent_max_abs_gap": max(numeric_gaps) if numeric_gaps else None,
           "rerun_vs_confirm": {k: acc[k] for k in ("n", "identical", "max_abs_diff", "missing")},
           "rerun_differences": acc["differences"][:200], "n_rerun_differences": len(acc["differences"]),
           "seconds": {"independent": round(t1 - t0, 1), "rerun": round(t2 - t1, 1)}}
    write_json(OUT_JSON, out)
    lines = ["# AUDIT: reproduction of the second study's numbers (post hoc)", "",
             f"Run {out['time']}, commit `{git.get('commit')}` (dirty: {git.get('dirty')}), against the confirmatory run "
             f"of {confirm['time']} (commit `{confirm['git'].get('commit')}`).", "",
             "## 1. Independent recomputation of the point estimates", "",
             f"Largest absolute gap to confirm.json over {len(numeric_gaps)} numeric quantities: "
             f"{out['independent_max_abs_gap']:.2e}.", "",
             "| corpus | quantity | confirm.json | recomputed |", "|---|---|---|---|"]
    for ds, q, a, b in rows:
        fa = f"{a:.6f}" if isinstance(a, float) else str(a)
        fb = f"{b:.6f}" if isinstance(b, float) else str(b)
        lines.append(f"| {ds} | {q} | {fa} | {fb} |")
    lines += ["", "## 2. Repetition of the confirmatory computation (same functions and seeds)", "",
              f"Leaves compared: {acc['n']}; identical: {acc['identical']}; differing: {len(acc['differences'])}; "
              f"largest numeric difference: {acc['max_abs_diff']:.2e}; fields present in only one file: {len(acc['missing'])}.", ""]
    for d in acc["differences"][:30]:
        lines.append(f"- `{d[0]}`: {d[1]} vs {d[2]}")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"rerun: {acc['n']} leaves, {acc['identical']} identical, {len(acc['differences'])} differ, "
          f"max diff {acc['max_abs_diff']:.2e}, missing {len(acc['missing'])}; seconds {out['seconds']}")


if __name__ == "__main__":
    main()
