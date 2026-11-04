"""LLM top-down topic taxonomy: the LLM baseline.

Adapted for term-based topic taxonomies from the generate-then-assign design of
TopicGPT (Pham et al., NAACL 2024) and TnT-LLM (Wan et al., KDD 2024), and the
LLM+corpus baseline of TaxoAdapt (Kargupta et al., ACL 2025), which prompt an
LLM with sampled documents to propose topics and assign the remaining documents
with a cheaper model. Top-down, one node at a time:

1. generate  the LLM sees `n_sample_docs` documents sampled from the node and
             the node's `n_candidates` most frequent terms (the shared term
             vocabulary, minus the terms its ancestors were given) and proposes
             min_children..max_children subtopics, each with a name, a one-line
             description and `terms_per_child` terms copied from the candidates.
             Terms outside the candidates are dropped; a subtopic keeps at least
             `min_child_terms` valid terms; a term goes to the first subtopic
             that names it.
2. assign    every document of the node goes to the subtopic whose description
             (name, description, terms) is closest to it in the base SBERT space
             that the improved builder embeds documents in.
3. terms     a child's ranked terms are its LLM terms (in the LLM's order), then
             the node's other terms whose CaseOLAP score is highest in that child,
             ranked by the shared ranker; terms spread evenly over the children
             (KL <= split_min_kl, as in the improved builder) stay at the parent.
4. recurse   to `max_depth`, with the same stopping sizes as the other builders.

The LLM runs with temperature 0 and the build seed; the seed also draws the
document samples. Every request and response is cached (taxorec.llm).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np

from taxorec.data import Corpus
from taxorec.llm import ChatClient
from taxorec.taxonomy.components import (caseolap_scores, cell_statistics, kl_representativeness, l2_normalize,
                                         rank_terms)
from taxorec.taxonomy.tree import ROOT, Taxonomy

PROMPT_VERSION = "llm_topdown/v1+enum"

SYSTEM = "You build topic taxonomies from text collections. You answer with a single JSON object."

USER = """Corpus: {domain}.

We are dividing the topic "{path}" into subtopics. Below are {n_docs} documents sampled at random from this topic (preprocessed text: lower-cased words and multi-word phrases) and {n_cands} candidate terms that occur in the topic's documents.

Task: propose between {kmin} and {kmax} subtopics that split "{topic}" into distinct, more specific themes which together cover most of its documents. Each subtopic must be narrower than "{topic}".
For each subtopic give:
- "name": 1 to 4 words
- "description": one sentence
- "terms": {n_terms} terms copied exactly from the candidate list, the most representative and specific first. A term may be used in only one subtopic. Do not invent terms.

Return JSON: {{"subtopics": [{{"name": "...", "description": "...", "terms": ["...", "..."]}}]}}

Documents:
{docs}

Candidate terms:
{cands}"""


@dataclass
class LLMTopDownConfig:
    model: str = "qwen3:14b"
    domain: str = ""
    n_sample_docs: int = 100
    doc_chars: int = 300
    n_candidates: int = 300
    min_children: int = 2
    max_children: int = 8
    terms_per_child: int = 10
    min_child_terms: int = 3
    split_min_kl: float = 0.25
    max_depth: int = 3
    min_terms_to_split: int = 30
    min_docs_to_split: int = 20
    constrain_terms: bool = True     # JSON-schema enum over the candidates (Ollama structured output)
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> "LLMTopDownConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _norm(term: str) -> str:
    return re.sub(r"[\s\-]+", "_", str(term).strip().lower())


class LLMTopDownBuilder:
    def __init__(self, cfg: LLMTopDownConfig, corpus: Corpus, encoder, client: ChatClient,
                 method: str = "llm_topdown", log=print):
        """encoder: a ContextEncoder (its encode_docs embeds documents with the
        base SBERT model, through the shared document cache; its base embeds
        the subtopic descriptions)."""
        self.cfg, self.corpus, self.encoder, self.client = cfg, corpus, encoder, client
        self.method, self.log = method, log
        self.n_parse_failures = 0
        self.n_invented_terms = 0

    def build(self) -> Taxonomy:
        c, corpus = self.cfg, self.corpus
        tax = Taxonomy(self.method, {**asdict(c), "prompt": PROMPT_VERSION,
                                     "encoder": getattr(self.encoder, "name", "")})
        all_docs = np.arange(corpus.n_docs)
        pool = np.flatnonzero(corpus.df > 0)
        tax.root.terms = [corpus.terms[i] for i in rank_terms(corpus, pool, all_docs)]
        tax.root.n_docs = corpus.n_docs
        self._expand(tax, ROOT, pool, all_docs, level=0, path=[], used=set())
        tax.params["llm_stats"] = {**self.client.stats(), "parse_failures": self.n_parse_failures,
                                   "invented_terms_dropped": self.n_invented_terms}
        return tax

    def _expand(self, tax: Taxonomy, node_id: str, pool: np.ndarray, docs: np.ndarray, level: int,
                path: list[str], used: set[str]) -> None:
        c, corpus = self.cfg, self.corpus
        node = tax.nodes[node_id]
        node.general_terms = list(node.terms)
        if level >= c.max_depth or len(pool) < c.min_terms_to_split or len(docs) < c.min_docs_to_split:
            return
        subtopics = self._generate(pool, docs, level, path, used)
        if len(subtopics) < c.min_children:
            return
        child_docs = self._assign(docs, subtopics)
        keep = [i for i, d in enumerate(child_docs) if len(d) > 0]
        if len(keep) < c.min_children:
            return
        subtopics = [subtopics[i] for i in keep]
        child_docs = [child_docs[i] for i in keep]

        # every other term of the node goes where its CaseOLAP score is highest,
        # unless it is spread evenly over the children (it then stays here)
        llm_ids = [corpus.ids(s["terms"]) for s in subtopics]
        fixed = set(np.concatenate(llm_ids).tolist())
        rest = np.array([t for t in pool if t not in fixed], dtype=np.int64)
        groups = [list(ids) for ids in llm_ids]
        general = np.zeros(0, dtype=np.int64)
        if len(rest):
            tf, df = cell_statistics(corpus, child_docs, rest)
            scores = caseolap_scores(tf, df)
            kl = kl_representativeness(scores)
            best = scores.argmax(axis=0)
            spread = (kl <= c.split_min_kl) | (scores.max(axis=0) <= 0)
            general = rest[spread]
            for i in range(len(subtopics)):
                groups[i] += rest[(best == i) & ~spread].tolist()
        placed = set(t for g in groups for t in g)
        node.general_terms = [t for t in node.terms if corpus.term_index[t] not in placed]

        for i, s in enumerate(subtopics):
            own = np.array(groups[i][len(llm_ids[i]):], dtype=np.int64)
            sib = [d for j, d in enumerate(child_docs) if j != i]
            ranked_rest = rank_terms(corpus, own, child_docs[i], sib) if len(own) else own
            terms = [corpus.terms[t] for t in llm_ids[i]] + [corpus.terms[t] for t in ranked_rest]
            child = tax.add_child(node_id, terms, int(len(child_docs[i])),
                                  {"name": s["name"], "description": s["description"]})
            child_pool = np.array(sorted(groups[i]), dtype=np.int64)
            self._expand(tax, child.id, child_pool, child_docs[i], level + 1, path + [s["name"]],
                         used | set(s["terms"]))
        self.log(f"[{self.method}] {node_id} level={level} docs={len(docs)} children={len(subtopics)} "
                 f"general={len(general)}")

    def _generate(self, pool, docs, level, path, used) -> list[dict]:
        c, corpus = self.cfg, self.corpus
        rng = np.random.default_rng((c.seed, level, len(docs)))
        sample = np.sort(rng.choice(docs, min(len(docs), c.n_sample_docs), replace=False))
        texts = [" ".join(t).replace("_", " ")[:c.doc_chars] for t in corpus.get_docs(sample)]
        df_node = np.diff(corpus.doc_term[docs][:, pool].tocsc().indptr)
        order = np.lexsort((pool, -df_node))
        cands = [corpus.terms[pool[i]] for i in order if df_node[i] > 0 and corpus.terms[pool[i]] not in used]
        cands = cands[:c.n_candidates]
        if len(cands) < c.min_children * c.min_child_terms:
            return []
        topic = path[-1] if path else "all documents"
        prompt = USER.format(domain=c.domain, path=" > ".join(["all documents"] + path), topic=topic,
                             n_docs=len(texts), n_cands=len(cands), kmin=c.min_children, kmax=c.max_children,
                             n_terms=c.terms_per_child,
                             docs="\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts)),
                             cands=", ".join(t.replace("_", " ") for t in cands))
        shown = [t.replace("_", " ") for t in cands]
        schema = None
        if self.cfg.constrain_terms:
            # constrained decoding: a term can only be one of the candidates
            schema = {"type": "object", "required": ["subtopics"], "properties": {"subtopics": {
                "type": "array", "minItems": c.min_children, "maxItems": c.max_children,
                "items": {"type": "object", "required": ["name", "description", "terms"], "properties": {
                    "name": {"type": "string"}, "description": {"type": "string"},
                    "terms": {"type": "array", "minItems": c.min_child_terms, "maxItems": c.terms_per_child,
                              "items": {"type": "string", "enum": shown}}}}}}}
        out = self.client.chat_json([{"role": "system", "content": SYSTEM},
                                     {"role": "user", "content": prompt}], seed=c.seed, schema=schema)
        if not out or not isinstance(out.get("subtopics"), list):
            self.n_parse_failures += 1
            return []
        allowed = {_norm(t): t for t in cands}
        taken, subtopics = set(), []
        for s in out["subtopics"][:c.max_children]:
            if not isinstance(s, dict):
                continue
            terms = []
            for t in s.get("terms", []) or []:
                key = _norm(t)
                if key not in allowed:
                    self.n_invented_terms += 1
                    continue
                if key in taken:
                    continue
                taken.add(key)
                terms.append(allowed[key])
            terms = terms[:c.terms_per_child]
            if len(terms) >= c.min_child_terms:
                subtopics.append({"name": str(s.get("name", "")).strip()[:80],
                                  "description": str(s.get("description", "")).strip()[:300], "terms": terms})
        return subtopics

    def _assign(self, docs: np.ndarray, subtopics: list[dict]) -> list[np.ndarray]:
        texts = [f"{s['name']}: {s['description']} Key terms: {', '.join(t.replace('_', ' ') for t in s['terms'])}"
                 for s in subtopics]
        base = getattr(self.encoder, "base", self.encoder)
        topic_vecs = l2_normalize(base.encode(texts))
        best = np.empty(len(docs), dtype=np.int64)
        for s in range(0, len(docs), 50000):
            d = l2_normalize(self.encoder.encode_docs(docs[s:s + 50000]))
            best[s:s + 50000] = (d @ topic_vecs.T).argmax(axis=1)
        return [docs[best == i] for i in range(len(subtopics))]
