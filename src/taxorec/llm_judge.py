"""LLM judge for the two human-evaluation tasks.

The judge answers exactly the questions annotators answered (the English text
of human_eval.INSTRUCTIONS), one item per request, temperature 0. It failed
calibration against the collected human answers (Cohen's kappa of 0.02 to 0.04
on relation items), so no reported result uses it; the module is kept so that
this check can be repeated.
Items are built by the same code path as the annotation batch: human_eval.rerank
on the build documents, child = top display_k terms, parent = its best terms not
shown for the child.
"""
from __future__ import annotations

import re

from taxorec.human_eval import rerank
from taxorec.llm import ChatClient

JUDGE_VERSION = "llm_judge/v1"

SYSTEM = "You are an annotator in a study of topic taxonomies. You answer with a single JSON object."

RELATION = """Each item shows a CHILD term group and a PARENT term group. Answer "yes" if the child group describes a more specific topic that belongs under the parent topic; otherwise "no".

CHILD: {child}
PARENT: {parent}

Return JSON: {{"answer": "yes"}} or {{"answer": "no"}}"""

# v2, chosen on the development datasets after v1 answered "no" to almost every item (it required
# every child term to be a strict subtype of a parent term; annotators judged the topics as wholes)
RELATION_V2 = """Each group of terms below describes one topic of a text collection. The PARENT group describes a broader topic and the CHILD group a candidate subtopic. Answer "yes" if the child's topic, taken as a whole, is a reasonable more specific topic that belongs under the parent's topic, the way a section belongs under a chapter. The terms do not have to be strict subtypes of each other, and a few noisy terms are normal. Answer "no" if the two topics are unrelated or the child is not narrower than the parent.

CHILD: {child}
PARENT: {parent}

Return JSON: {{"answer": "yes"}} or {{"answer": "no"}}"""

INTRUSION = """The item shows six terms. Five share one topic; one does not. Answer with the number (1-6) of the term that does not belong.

{terms}

Return JSON: {{"answer": <number from 1 to 6>}}"""


def _pretty(terms) -> str:
    return ", ".join(t.replace("_", " ") for t in terms)


def judge_relation(client: ChatClient, child_terms, parent_terms, seed: int = 0, version: int = 2) -> int | None:
    template = RELATION_V2 if version == 2 else RELATION
    out = client.chat_json([{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": template.format(child=_pretty(child_terms),
                                                                        parent=_pretty(parent_terms))}], seed=seed)
    ans = str((out or {}).get("answer", "")).strip().lower()
    return 1 if ans.startswith("y") else 0 if ans.startswith("n") else None


def judge_intrusion(client: ChatClient, terms, seed: int = 0) -> int | None:
    """0-based index of the term the judge picks, or None."""
    lines = "\n".join(f"{i + 1}. {t.replace('_', ' ')}" for i, t in enumerate(terms))
    out = client.chat_json([{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": INTRUSION.format(terms=lines)}], seed=seed)
    m = re.search(r"\d+", str((out or {}).get("answer", "")))
    if not m:
        return None
    k = int(m.group()) - 1
    return k if 0 <= k < len(terms) else None


def relation_items(tax, corpus, top_k: int = 10, display_k: int = 5) -> list[dict]:
    """Every parent-child edge below the root, displayed as in the annotation batch."""
    shown_tax, _ = rerank(tax, corpus, top_k)
    items = []
    for parent, child in shown_tax.edges(include_root=False):
        if not parent.terms or not child.terms:
            continue
        child_terms = child.terms[:display_k]
        parent_terms = [t for t in parent.terms if t not in set(child_terms)][:display_k]
        items.append({"node_id": child.id, "level": child.level, "child_terms": child_terms,
                      "parent_terms": parent_terms})
    return items
