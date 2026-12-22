"""EXPLORATORY (post hoc, written after the single confirmatory run of
tools/meta_eval.py): three robustness analyses that the plan did not include.

  A. Relations nested in parents. Children of the same parent share the parent
     and often its shown terms, so they need not be independent. The primary
     tests on Baby, the per-corpus rho of every measure and the pooled
     node-NPMI criterion are repeated with a bootstrap that resamples whole
     parent groups within each method, crossed with annotators as before.
  B. Uncertainty of the system-level comparison. Two-way bootstrap intervals
     for the difference between the two methods' means over the judged
     relations, for people and for every measure, per corpus: relations (A:
     parent groups) resampled within method, annotators resampled.
  C. Is the combination better than its parts? Paired two-way bootstrap of
     rho(M7) - rho(Mk) for the single relation measures M3 to M6, per corpus
     and pooled (Fisher z, as in the plan).

Measure values are those of the confirmatory run (outputs/_meta_eval/confirm.json);
votes come from the response files, read with the runner's own loader. The
read of the Baby judgments is recorded first in
outputs/baby_products/eval/exploratory_access.json. Intervals are 95%
percentile intervals, not adjusted for multiplicity; p-values in A are
one-sided as in the plan and Holm-adjusted over H1 to H4 only. Writes
outputs/_exploratory/meta_eval_robustness.json and META_EVAL_ROBUSTNESS.md and
refuses to overwrite them.

usage: python tools/exploratory/exploratory_meta_eval_robustness.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import meta_eval as ME  # noqa: E402  tools/meta_eval.py, the runner of the study

from taxorec.common import ensure_dir, git_info, load_config, read_json, write_json  # noqa: E402
from taxorec.meta_eval import (MEASURES, PRIMARY, SMALLEST_RHO_OF_INTEREST, Judged, bootstrap, corpus_seed,  # noqa: E402
                               fisher_pool, interval, one_sided_p, spearman)
from taxorec.stats import holm  # noqa: E402

CONFIRM = Path("outputs/_meta_eval/confirm.json")
OUT_JSON = Path("outputs/_exploratory/meta_eval_robustness.json")
OUT_MD = Path("outputs/_exploratory/META_EVAL_ROBUSTNESS.md")
ACCESS = Path("outputs/baby_products/eval/exploratory_access.json")
CORPORA = [ME.HELD_OUT] + ME.DEV
NAMES = {"baby_products": "Baby", "amazon_fashion": "Fashion", "dblp": "DBLP"}
N_BOOT = 10000
SEED_A, SEED_B, SEED_C = 2526, 2726, 2926          # new seeds, none of the plan's
SINGLE = ["clnpmi", "p_parent_child", "p_child_parent", "embed_sim"]


def record_access(git: dict) -> None:
    log = read_json(ACCESS) if ACCESS.exists() else {}
    log.setdefault("history", []).append({"step": "exploratory_meta_eval_robustness",
                                          "time": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git,
                                          "reads": "relation judgments"})
    ensure_dir(ACCESS.parent)
    write_json(ACCESS, log)


def load(ds: str, confirm: dict) -> tuple[Judged, np.ndarray]:
    """Votes from the response files, measures from confirm.json, and the
    parent of every relation (method and parent node)."""
    cfg = load_config(f"configs/{ds}.yaml")
    L, key, fdir, manifest = ME._frozen(cfg)
    items, annotators, votes, _ = ME._votes(L, key, "relation")
    stored = {it["item_id"]: it for it in confirm["corpora"][ds]["items"]}
    ids = [it["item_id"] for it in items]
    if ids != [it["item_id"] for it in confirm["corpora"][ds]["items"]] or any(
            (stored[it["item_id"]]["builder"], stored[it["item_id"]]["level"]) != (it["method"], it["level"])
            for it in items):
        raise RuntimeError(f"{ds}: items differ from confirm.json")
    measures = {m: np.array([stored[i][m] for i in ids], dtype=float) for m in ME.ALL}
    judged = Judged(ds, ids, np.array([it["method"] for it in items]), np.array([it["level"] for it in items]),
                    votes, annotators, measures)
    if np.max(np.abs(judged.target() - np.array([stored[i]["human"] for i in ids]))) > 1e-12:
        raise RuntimeError(f"{ds}: human scores differ from confirm.json")
    taxes = {m: ME._taxonomy(fdir, manifest, m) for m in sorted({it["method"] for it in items})}
    parent = np.array([f"{it['method']}:{taxes[it['method']].nodes[it['node_id']].parent}" for it in items])
    return judged, parent


def strata(j: Judged, parent: np.ndarray, clustered: bool) -> list:
    """Per method: the units to resample (single relations or parent groups)."""
    out = []
    for b in sorted(set(j.builder)):
        idx = np.flatnonzero(j.builder == b)
        if clustered:
            out.append([idx[parent[idx] == g] for g in sorted(set(parent[idx]))])
        else:
            out.append([np.array([i]) for i in idx])
    return out


def resample(rng, units_by_method: list) -> np.ndarray:
    return np.concatenate([np.concatenate([u[k] for k in rng.integers(0, len(u), len(u))]) for u in units_by_method])


def replicates(corpora: list, parents: list, clustered: bool, n_boot: int, seed: int, measures: list) -> dict:
    """Two-way bootstrap (annotators drawn jointly by code across the given
    corpora, as in the plan): rho per measure, and the method difference of
    the means of the target and of every measure."""
    rng = np.random.default_rng(seed)
    codes = sorted(set().union(*(c.annotators for c in corpora)))
    col_of = [{a: i for i, a in enumerate(c.annotators)} for c in corpora]
    units = [strata(c, p, clustered) for c, p in zip(corpora, parents)]
    rho = np.full((n_boot, len(corpora), len(measures)), np.nan)
    diff = np.full((n_boot, len(corpora), len(measures) + 1), np.nan)
    for t in range(n_boot):
        drawn = rng.integers(0, len(codes), len(codes))
        for j, c in enumerate(corpora):
            cols = [col_of[j][codes[k]] for k in drawn if codes[k] in col_of[j]]
            rows = resample(rng, units[j])
            if not cols:
                continue
            y = c.target(rows, cols)
            imp, tg = c.builder[rows] == "improved", c.builder[rows] == "taxogen"
            diff[t, j, 0] = np.nanmean(y[imp]) - np.nanmean(y[tg])
            for m, name in enumerate(measures):
                x = c.measures[name][rows]
                rho[t, j, m] = spearman(x, y)
                diff[t, j, m + 1] = np.nanmean(x[imp]) - np.nanmean(x[tg])
    return {"rho": rho, "diff": diff}


def primary(j: Judged, rho: np.ndarray, measures: list, confirm: dict) -> list:
    col = {m: k for k, m in enumerate(measures)}
    point = {m: confirm["secondary"]["per_corpus"][j.name][m]["rho"] for m in measures}
    rows = []
    for hyp, a, b in PRIMARY:
        dist = rho[:, col[a]] - (rho[:, col[b]] if b else 0.0)
        rows.append({"hypothesis": hyp, "estimate": point[a] - (point[b] if b else 0.0),
                     "ci95": interval(dist), "p_one_sided": one_sided_p(dist)})
    for row, adj in zip(rows, holm([r["p_one_sided"] for r in rows])):
        row["p_holm"] = float(adj)
        row["conclusion"] = "established" if adj < 0.05 and row["estimate"] > 0 else "not established"
    return rows


def main() -> None:
    if OUT_JSON.exists() or OUT_MD.exists():
        sys.exit(f"{OUT_JSON} or {OUT_MD} exists; move it away first")
    git = git_info(".")
    record_access(git)
    confirm = read_json(CONFIRM)
    loaded = [load(ds, confirm) for ds in CORPORA]
    js, ps = [x[0] for x in loaded], [x[1] for x in loaded]
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git, "n_boot": N_BOOT,
           "seeds": {"A": SEED_A, "B": SEED_B, "C": SEED_C},
           "parents": {j.name: {"relations": j.n_items, "parent_groups": int(len(set(p)))} for j, p in zip(js, ps)}}

    # A and B: per corpus, clustered and item-level replicates of rho and of the method differences
    per = {}
    for j, p in zip(js, ps):
        cl = replicates([j], [p], True, N_BOOT, corpus_seed(SEED_A, j.name), MEASURES)
        it = replicates([j], [p], False, N_BOOT, corpus_seed(SEED_B, j.name), MEASURES)
        sl = confirm["system_level"][j.name]
        per[j.name] = {
            "rho_clustered": {m: {"rho": confirm["secondary"]["per_corpus"][j.name][m]["rho"],
                                  "ci95": interval(cl["rho"][:, 0, k])} for k, m in enumerate(MEASURES)},
            "system": {name: {"difference": sl["human"] if name == "human" else sl[name]["difference"],
                              "ci95_relations": interval(it["diff"][:, 0, k]),
                              "ci95_parent_groups": interval(cl["diff"][:, 0, k])}
                       for k, name in enumerate(["human"] + MEASURES)},
        }
        if j.name == ME.HELD_OUT:
            res["primary_clustered"] = primary(j, cl["rho"][:, 0, :], MEASURES, confirm)
    res["per_corpus"] = per

    # A: pooled rho of every measure with parent groups resampled (annotators drawn jointly by code)
    joint = replicates(js, ps, True, N_BOOT, SEED_A + 100, MEASURES)

    def ns(m):  # pairs per corpus behind the pooled estimate, as in describe()
        return [confirm["secondary"]["per_corpus"][j.name][m]["n"] for j in js]

    res["pooled_clustered"] = {m: {"rho": confirm["secondary"]["pooled"][m]["rho"],
                                   "ci95": interval(fisher_pool(joint["rho"][:, :, k], ns(m)))}
                               for k, m in enumerate(MEASURES)}
    hi = res["pooled_clustered"]["node_npmi"]["ci95"][1]
    res["node_npmi_check_clustered"] = {"pooled_ci95_high": hi, "no_useful_agreement": bool(hi < SMALLEST_RHO_OF_INTEREST)}

    # C: paired differences rho(M7) - rho(Mk), the plan's item-level two-way bootstrap
    paired = {}
    names = ["combined"] + SINGLE
    for j in js:
        bs = bootstrap([j], names, n_boot=N_BOOT, seed=corpus_seed(SEED_C, j.name))["rho"][:, 0, :]
        pt = confirm["secondary"]["per_corpus"][j.name]
        paired[j.name] = {m: {"difference": pt["combined"]["rho"] - pt[m]["rho"],
                              "ci95": interval(bs[:, 0] - bs[:, k + 1])} for k, m in enumerate(SINGLE)}
    jb = bootstrap(js, names, n_boot=N_BOOT, seed=SEED_C + 100)["rho"]
    pooled = {m: fisher_pool(jb[:, :, k], ns(m)) for k, m in enumerate(names)}
    pc = confirm["secondary"]["pooled"]
    paired["pooled"] = {m: {"difference": pc["combined"]["rho"] - pc[m]["rho"],
                            "ci95": interval(pooled["combined"] - pooled[m])} for m in SINGLE}
    res["combined_minus_single"] = paired
    write_json(OUT_JSON, res)
    OUT_MD.write_text(report(res, confirm), encoding="utf-8")
    print(report(res, confirm))


def _ci(ci) -> str:
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def report(res: dict, confirm: dict) -> str:
    L = ["# EXPLORATORY: robustness of the second study (post hoc)", "",
         f"Run {res['time']}, commit `{res['git'].get('commit')}` (dirty: {res['git'].get('dirty')}); measure values "
         f"from the confirmatory run of {confirm['time']}. {res['n_boot']} replicates per bootstrap; seeds "
         f"{res['seeds']}. 95% percentile intervals, not adjusted for multiplicity.", "",
         "Relations and parent groups: " + ", ".join(
             f"{NAMES[d]} {v['relations']} in {v['parent_groups']}" for d, v in res["parents"].items()) + ".", "",
         "## A. Primary tests on Baby with parent groups resampled", "",
         "| | estimate | 95% CI (relations, plan) | p_Holm (plan) | 95% CI (parent groups) | p (one-sided) | p_Holm | conclusion |",
         "|---|---|---|---|---|---|---|---|"]
    plan = {t["hypothesis"]: t for t in confirm["primary"]["tests"]}
    for r in res["primary_clustered"]:
        p = plan[r["hypothesis"]]
        L.append(f"| {r['hypothesis']} | {r['estimate']:.2f} | {_ci(p['ci95'])} | {p['p_holm']:.4f} | {_ci(r['ci95'])} | "
                 f"{r['p_one_sided']:.4f} | {r['p_holm']:.4f} | {r['conclusion']} |")
    c = res["node_npmi_check_clustered"]
    L += ["", f"Pooled node NPMI with parent groups resampled: rho {res['pooled_clustered']['node_npmi']['rho']:.2f}, "
              f"95% CI {_ci(res['pooled_clustered']['node_npmi']['ci95'])}; upper bound below "
              f"{SMALLEST_RHO_OF_INTEREST:.2f}: {'yes' if c['no_useful_agreement'] else 'no'} "
              f"(plan: {_ci(confirm['secondary']['pooled']['node_npmi']['rho_ci95'])}).", "",
          "Per-corpus and pooled rho with parent groups resampled (plan's intervals in brackets below each):", "",
          "| measure | " + " | ".join(NAMES[d] for d in res["per_corpus"]) + " | pooled |", "|---|---|---|---|---|"]
    for m in MEASURES:
        cells = [f"{v['rho_clustered'][m]['rho']:.2f} {_ci(v['rho_clustered'][m]['ci95'])} "
                 f"(plan {_ci(confirm['secondary']['per_corpus'][d][m]['rho_ci95'])})" for d, v in res["per_corpus"].items()]
        pc = res["pooled_clustered"][m]
        cells.append(f"{pc['rho']:.2f} {_ci(pc['ci95'])} (plan {_ci(confirm['secondary']['pooled'][m]['rho_ci95'])})")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    L += ["", "## B. Improved minus TaxoGen over the judged relations, with 95% intervals", "",
          "| | " + " | ".join(NAMES[d] for d in res["per_corpus"]) + " |", "|---|---|---|---|"]
    for name in ["human"] + MEASURES:
        cells = []
        for d, v in res["per_corpus"].items():
            s = v["system"][name]
            cells.append(f"{s['difference']:+.3f} {_ci(s['ci95_relations'])} / {_ci(s['ci95_parent_groups'])}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "Cells: difference, interval with relations resampled / interval with parent groups resampled.", "",
          "## C. rho(M7) minus rho of each single relation measure, paired bootstrap", "",
          "| measure | " + " | ".join(NAMES.get(d, d) for d in res["combined_minus_single"]) + " |", "|---|---|---|---|---|"]
    for m in SINGLE:
        L.append(f"| M7 - {m} | " + " | ".join(
            f"{v[m]['difference']:+.2f} {_ci(v[m]['ci95'])}" for v in res["combined_minus_single"].values()) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
