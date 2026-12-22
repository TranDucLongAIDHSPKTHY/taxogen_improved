"""EXPLORATORY (post hoc, written after the single confirmatory run of
tools/meta_eval.py): why relation measures that rank single relations well
can still order the two methods against the annotators.

For every corpus and method it reports the mean of each relation measure over
the relations that most annotators accepted and over those they rejected
(ties count as rejected, as in the AUC of the plan). At the same verdict, a
measure without a method offset should give both methods similar means. It
also prints the example relations quoted in the paper, with their terms.

Input: outputs/_meta_eval/confirm.json (per-relation values) and the answer
keys in outputs/<dataset>/human_eval/batch/ (for the terms; from the data
package). Nothing reads test documents or recomputes a measure.

usage: python tools/exploratory/exploratory_meta_eval_offset.py OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np

from taxorec.common import git_info

RES = Path("outputs/_meta_eval/confirm.json")
MEASURES = {"clnpmi": "M3 cross-level NPMI", "p_parent_child": "M4 P(parent|child)",
            "embed_sim": "M6 embedding similarity", "combined": "M7 combined (mean rank)"}
NAMES = {"baby_products": "Baby", "amazon_fashion": "Fashion", "dblp": "DBLP"}
EXAMPLES = [("dblp", "R024"), ("baby_products", "R009"), ("baby_products", "R012")]


def by_verdict(items: list) -> dict:
    builder = np.array([it["builder"] for it in items])
    accepted = np.array([it["human"] for it in items]) > 0.5
    out = {}
    for m in MEASURES:
        x = np.array([it[m] for it in items], dtype=float)
        out[m] = {f"{b}_{v}": {"mean": float(x[(builder == b) & (accepted if v == "accepted" else ~accepted)].mean()),
                               "n": int(((builder == b) & (accepted if v == "accepted" else ~accepted)).sum())}
                  for b in ("improved", "taxogen") for v in ("accepted", "rejected")}
    return out


def example(ds: str, item_id: str, items: list) -> dict:
    key = json.loads(Path(f"outputs/{ds}/human_eval/batch/KEY_DO_NOT_SHARE.json").read_text(encoding="utf-8"))
    terms = next(it for it in key["relation"] if it["item_id"] == item_id)
    row = next(it for it in items if it["item_id"] == item_id)
    ranks = {}
    for m in ("node_npmi", *MEASURES):
        x = np.array([it[m] for it in items], dtype=float)
        ranks[m] = int(np.sum(x > row[m]) + 1)            # 1 = highest of the corpus
    return {"corpus": ds, "item_id": item_id, "builder": row["builder"], "human": row["human"],
            "child_terms": terms["child_terms"], "parent_terms": terms["parent_terms"],
            "values": {m: row[m] for m in ("node_npmi", *MEASURES)}, "rank_of_n": ranks, "n": len(items)}


def main(out_dir: str):
    res = json.loads(RES.read_text(encoding="utf-8"))
    if res["stage"] != "confirm" or res.get("forced"):
        raise SystemExit("needs the unforced confirmatory run")
    out = {"source": str(RES), "source_run": {"time": res["time"], "commit": res["git"].get("commit")},
           "git": git_info("."),
           "by_verdict": {ds: by_verdict(c["items"]) for ds, c in res["corpora"].items()},
           "examples": [example(ds, i, res["corpora"][ds]["items"]) for ds, i in EXAMPLES]}
    lines = ["# EXPLORATORY: method offsets of the relation measures (post hoc)", "",
             f"Source: `{RES}` (run {res['time']}, commit `{res['git'].get('commit')}`). Mean of each measure "
             "over the relations most annotators accepted or rejected (ties: rejected).", ""]
    for ds, block in out["by_verdict"].items():
        lines += [f"## {NAMES[ds]}", "", "| measure | Imp. accepted | TG accepted | Imp. rejected | TG rejected |",
                  "|---|---|---|---|---|"]
        for m, label in MEASURES.items():
            d = block[m]
            lines.append(f"| {label} | " + " | ".join(
                f"{d[k]['mean']:.3f} (n={d[k]['n']})" for k in
                ("improved_accepted", "taxogen_accepted", "improved_rejected", "taxogen_rejected")) + " |")
        lines.append("")
    lines += ["## Example relations", ""]
    for e in out["examples"]:
        vals = ", ".join(f"{m} {v:.3f} (rank {e['rank_of_n'][m]}/{e['n']})" for m, v in e["values"].items())
        lines.append(f"- {NAMES[e['corpus']]} {e['item_id']} ({e['builder']}), human {e['human']:.2f}: child "
                     f"{', '.join(e['child_terms'])} | parent {', '.join(e['parent_terms'])} | {vals}")
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "meta_eval_offset.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (od / "META_EVAL_OFFSET.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
