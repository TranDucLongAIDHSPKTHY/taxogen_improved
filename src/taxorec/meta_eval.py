"""Second study: automatic measures of parent-child relations against human
judgments (plan: docs/META_EVAL_PLAN.md; runner: tools/meta_eval.py).

Each human-judged relation item shows a child node by its top terms and its
parent by its best terms not shown for the child. For every item the measures
below are computed on the build documents (train + validation), the documents
the trees and the shown terms come from; the test documents are never read.

  node_npmi       M1  NPMI of the child node's top 10 terms (the method's own
                      ranking), as in the main automatic metric
  shown_npmi      M2  NPMI of the shown child terms
  clnpmi          M3  cross-level NPMI: mean NPMI over every (shown child
                      term, shown parent term) pair
  p_parent_child  M4  share of the documents containing a shown child term
                      that also contain a shown parent term (subsumption)
  p_child_parent  M5  the reverse share
  embed_sim       M6  cosine between the mean SBERT vectors of the shown child
                      terms and of the shown parent terms
  combined        M7  mean of the within-corpus ranks of M3, M4 and M6

Controls and a robustness variant (secondary analyses):

  node_npmi_eps   M1 with gensim's smoothing: log((p_ij + e) / (p_i p_j)) /
                      -log(p_ij + e), e = 1e-12
  p_parent        share of all documents containing a shown parent term
  child_logdf     mean log10 document frequency of the shown child terms
  lift            M4 divided by p_parent (subsumption corrected for how common
                      the parent terms are)

The target of an item is the share of annotators who judged the relation
valid. Uncertainty comes from a two-way bootstrap: items are resampled within
builder, annotators are resampled (jointly across corpora, by code, when
corpora are pooled), and the target is recomputed in every replicate.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, replace
from itertools import combinations, product

import numpy as np
from scipy.stats import rankdata

from taxorec.data import Corpus
from taxorec.stats import holm
from taxorec.taxonomy.evaluate import npmi

MEASURES = ["node_npmi", "shown_npmi", "clnpmi", "p_parent_child", "p_child_parent", "embed_sim", "combined"]
CONTROLS = ["node_npmi_eps", "p_parent", "child_logdf", "lift"]
COMBINED_PARTS = ("clnpmi", "p_parent_child", "embed_sim")
EPS = 1e-12
LABELS = {
    "node_npmi": "M1 node NPMI (top 10)",
    "shown_npmi": "M2 NPMI of shown child terms",
    "clnpmi": "M3 cross-level NPMI",
    "p_parent_child": "M4 P(parent | child)",
    "p_child_parent": "M5 P(child | parent)",
    "embed_sim": "M6 embedding similarity",
    "combined": "M7 combined (M3, M4, M6)",
    "node_npmi_eps": "M1 with gensim smoothing",
    "p_parent": "control: P(parent)",
    "child_logdf": "control: child term frequency",
    "lift": "M4 / P(parent)",
}
# the confirmatory family, tested on the held-out corpus only
PRIMARY = [("H1", "clnpmi", None), ("H2", "p_parent_child", None), ("H3", "embed_sim", None),
           ("H4", "combined", "node_npmi")]
SMALLEST_RHO_OF_INTEREST = 0.30


def _pair_npmi(pij: float, pi: float, pj: float) -> float:
    """One term pair, scored exactly as in taxonomy.evaluate.npmi."""
    if pij == 0 or pi == 0 or pj == 0:
        return -1.0
    if pij == 1:
        return 1.0
    return float(np.log(pij / (pi * pj)) / -np.log(pij))


def npmi_smoothed(corpus: Corpus, term_ids, eps: float = EPS) -> float:
    """Mean pairwise NPMI with gensim's c_npmi convention (eps added to the
    joint probability instead of scoring a pair that never co-occurs -1)."""
    term_ids = np.asarray(term_ids, dtype=np.int64)
    if len(term_ids) < 2:
        return float("nan")
    b = (corpus.term_doc[:, term_ids] > 0).astype(np.float64)
    co = (b.T @ b).toarray()
    n = corpus.n_docs
    p = np.diag(co) / n
    vals = [np.log((co[i, j] / n + eps) / (p[i] * p[j])) / -np.log(co[i, j] / n + eps)
            for i in range(len(term_ids)) for j in range(i + 1, len(term_ids)) if p[i] > 0 and p[j] > 0]
    return float(np.mean(vals)) if vals else float("nan")


def cross_npmi(corpus: Corpus, child_ids, parent_ids) -> float:
    """Mean NPMI over every (child term, parent term) pair; a pair that never
    co-occurs scores -1, as in the main metric. A term in both lists is not
    paired with itself (the shown lists are disjoint by construction)."""
    child_ids = np.asarray(child_ids, dtype=np.int64)
    parent_ids = np.asarray(parent_ids, dtype=np.int64)
    if len(child_ids) == 0 or len(parent_ids) == 0:
        return float("nan")
    ids = np.concatenate([child_ids, parent_ids])
    b = (corpus.term_doc[:, ids] > 0).astype(np.float64)
    co = (b.T @ b).toarray()
    n = corpus.n_docs
    p = np.diag(co) / n
    k = len(child_ids)
    vals = [_pair_npmi(co[i, j] / n, p[i], p[j])
            for i, j in product(range(k), range(k, len(ids))) if ids[i] != ids[j]]
    return float(np.mean(vals)) if vals else float("nan")


def subsumption(corpus: Corpus, child_ids, parent_ids) -> tuple[float, float]:
    """(P(parent | child), P(child | parent)) over documents, where a document
    contains a list when it contains any of its terms."""
    dc = corpus.docs_with_any(child_ids)
    dp = corpus.docs_with_any(parent_ids)
    both = np.intersect1d(dc, dp, assume_unique=True).size
    return (both / dc.size if dc.size else float("nan"),
            both / dp.size if dp.size else float("nan"))


def embedding_similarity(encoder, child_terms, parent_terms) -> float:
    """Cosine between the mean (unit-length) term vectors of the two lists."""
    if not child_terms or not parent_terms:
        return float("nan")
    a = np.asarray(encoder.encode_terms(list(child_terms)), dtype=np.float64).mean(axis=0)
    b = np.asarray(encoder.encode_terms(list(parent_terms)), dtype=np.float64).mean(axis=0)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(a @ b / (na * nb))


def item_measures(corpus: Corpus, encoder, child_terms, parent_terms, node_terms,
                  top_k: int = 10) -> tuple[dict, int]:
    """M1 to M6 and the controls for one relation item, and the number of
    shown or node terms missing from the corpus vocabulary (dropped from the
    measures)."""
    node_terms = list(node_terms)[:top_k]
    c_ids, p_ids, n_ids = corpus.ids(child_terms), corpus.ids(parent_terms), corpus.ids(node_terms)
    p_pc, p_cp = subsumption(corpus, c_ids, p_ids)
    p_parent = corpus.docs_with_any(p_ids).size / corpus.n_docs if len(p_ids) else float("nan")
    values = {
        "node_npmi": npmi(corpus, n_ids),
        "shown_npmi": npmi(corpus, c_ids),
        "clnpmi": cross_npmi(corpus, c_ids, p_ids),
        "p_parent_child": p_pc,
        "p_child_parent": p_cp,
        "embed_sim": embedding_similarity(encoder, child_terms, parent_terms),
        "node_npmi_eps": npmi_smoothed(corpus, n_ids),
        "p_parent": p_parent,
        "child_logdf": float(np.mean(np.log10(corpus.df[c_ids]))) if len(c_ids) else float("nan"),
        "lift": p_pc / p_parent if p_parent and np.isfinite(p_pc) else float("nan"),
    }
    missing = (len(child_terms) - len(c_ids)) + (len(parent_terms) - len(p_ids)) + (len(node_terms) - len(n_ids))
    return values, int(missing)


def combined_score(values: dict, parts=COMBINED_PARTS) -> np.ndarray:
    """M7: mean of the ranks of `parts` within one corpus (average ranks for
    ties); undefined for an item where any part is undefined."""
    stack = np.vstack([np.asarray(values[p], dtype=np.float64) for p in parts])
    ok = np.all(np.isfinite(stack), axis=0)
    out = np.full(stack.shape[1], np.nan)
    if ok.any():
        out[ok] = np.mean([rankdata(row[ok]) for row in stack], axis=0)
    return out


def spearman(x, y) -> float:
    """Spearman rho (Pearson correlation of average ranks) over the pairs
    where both values are defined; nan with fewer than 3 pairs or no spread."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    rx, ry = rankdata(x[ok]), rankdata(y[ok])
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def auc(score, positive) -> float:
    """Area under the ROC curve of `score` for the boolean label `positive`
    (ties count one half); nan when a class is empty."""
    score = np.asarray(score, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    ok = np.isfinite(score)
    score, positive = score[ok], positive[ok]
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def majority(target) -> np.ndarray:
    """Majority label of an item: more than half judged it valid (a tie is not valid)."""
    return np.asarray(target, dtype=np.float64) > 0.5


@dataclass
class Judged:
    """One corpus: votes (items x annotators; 1, 0, nan when missing) and the
    item-level measures, in the same item order."""
    name: str
    item_ids: list
    builder: np.ndarray
    level: np.ndarray
    votes: np.ndarray
    annotators: list
    measures: dict

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def target(self, rows=None, cols=None) -> np.ndarray:
        v = self.votes if rows is None else self.votes[rows]
        if cols is not None:
            v = v[:, cols]
        out = np.full(v.shape[0], np.nan)
        counts = np.sum(np.isfinite(v), axis=1)
        has = counts > 0
        out[has] = np.nansum(v[has], axis=1) / counts[has]
        return out

    def subset(self, mask) -> "Judged":
        mask = np.asarray(mask, dtype=bool)
        return replace(self, item_ids=[i for i, m in zip(self.item_ids, mask) if m],
                       builder=self.builder[mask], level=self.level[mask], votes=self.votes[mask],
                       measures={k: np.asarray(v)[mask] for k, v in self.measures.items()})


def bootstrap(corpora: list, measures: list, n_boot: int = 10000, seed: int = 2026) -> dict:
    """Two-way bootstrap of Spearman rho and AUC (majority label) per
    replicate, corpus and measure: arrays of shape (n_boot, corpora, measures).
    Items are resampled within builder in each corpus. Annotator codes are
    drawn from the union of the corpora's codes, as many as the union holds,
    and each corpus keeps the drawn codes it has; with one corpus this is the
    usual two-way bootstrap. The target is recomputed in every replicate."""
    rng = np.random.default_rng(seed)
    codes = sorted(set().union(*(c.annotators for c in corpora)))
    col_of = [{a: i for i, a in enumerate(c.annotators)} for c in corpora]
    strata = [[np.flatnonzero(c.builder == b) for b in sorted(set(c.builder))] for c in corpora]
    rho = np.full((n_boot, len(corpora), len(measures)), np.nan)
    area = np.full_like(rho, np.nan)
    for t in range(n_boot):
        drawn = rng.integers(0, len(codes), len(codes))
        for j, c in enumerate(corpora):
            cols = [col_of[j][codes[k]] for k in drawn if codes[k] in col_of[j]]
            rows = np.concatenate([rng.choice(s, s.size) for s in strata[j]])
            if not cols:
                continue
            y = c.target(rows, cols)
            label = majority(y)
            for m, name in enumerate(measures):
                x = c.measures[name][rows]
                rho[t, j, m] = spearman(x, y)
                area[t, j, m] = auc(x, label)
    return {"rho": rho, "auc": area, "n_boot": n_boot, "seed": seed, "annotator_codes": codes}


def one_sided_p(boot) -> float:
    """Share of replicates at or below 0 (with the +1 correction used by
    stats._two_sided_p); replicates where the statistic is undefined are dropped."""
    b = np.asarray(boot, dtype=np.float64)
    b = b[np.isfinite(b)]
    return float((np.sum(b <= 0) + 1) / (b.size + 1))


def interval(boot, alpha: float = 0.05) -> list:
    b = np.asarray(boot, dtype=np.float64)
    b = b[np.isfinite(b)]
    if not b.size:
        return [float("nan"), float("nan")]
    lo, hi = np.quantile(b, [alpha / 2, 1 - alpha / 2])
    return [float(lo), float(hi)]


def fisher_pool(rhos, n_items) -> np.ndarray:
    """Pooled correlation: mean of Fisher-z values weighted by n - 3, back-
    transformed. Works on the last axis (corpora), e.g. replicates x corpora."""
    r = np.clip(np.asarray(rhos, dtype=np.float64), -0.999999, 0.999999)
    w = np.asarray(n_items, dtype=np.float64) - 3
    return np.tanh(np.sum(w * np.arctanh(r), axis=-1) / w.sum())


def point_estimates(judged: Judged, measures: list) -> dict:
    y = judged.target()
    label = majority(y)
    return {m: {"rho": spearman(judged.measures[m], y), "auc": auc(judged.measures[m], label),
                "n": int(np.sum(np.isfinite(judged.measures[m]) & np.isfinite(y)))} for m in measures}


def primary_tests(judged: Judged, n_boot: int = 10000, seed: int = 2026, alpha: float = 0.05) -> dict:
    """H1 to H3: rho(M3), rho(M4), rho(M6) above 0; H4: rho(M7) - rho(M1)
    above 0. One-sided bootstrap p, Holm over the four."""
    names = sorted({m for _, a, b in PRIMARY for m in (a, b) if m})
    boot = bootstrap([judged], names, n_boot=n_boot, seed=seed)["rho"][:, 0, :]
    col = {m: i for i, m in enumerate(names)}
    point = point_estimates(judged, names)
    rows = []
    for hyp, a, b in PRIMARY:
        dist = boot[:, col[a]] - (boot[:, col[b]] if b else 0.0)
        est = point[a]["rho"] - (point[b]["rho"] if b else 0.0)
        rows.append({"hypothesis": hyp, "statistic": f"rho({a})" + (f" - rho({b})" if b else ""),
                     "estimate": float(est), "ci95": interval(dist), "p_one_sided": one_sided_p(dist),
                     "n_replicates_used": int(np.isfinite(dist).sum())})
    for row, adj in zip(rows, holm([r["p_one_sided"] for r in rows])):
        row["p_holm"] = float(adj)
        row["conclusion"] = "established" if adj < alpha and row["estimate"] > 0 else "not established"
    return {"corpus": judged.name, "n_items": judged.n_items, "n_annotators": len(judged.annotators),
            "n_boot": n_boot, "seed": seed, "alpha": alpha, "tests": rows}


def split_half_ceiling(judged: Judged) -> dict:
    """Reliability of the target and the highest rho a measure can reach with
    it. Spearman rho between the targets of two halves of the annotators
    (floor(n/2) and the rest), averaged over every such split, is stepped up
    with Spearman-Brown (factor 2); the ceiling is its square root."""
    n = len(judged.annotators)
    rhos = []
    for half in combinations(range(n), n // 2):
        rest = [k for k in range(n) if k not in half]
        rhos.append(spearman(judged.target(cols=list(half)), judged.target(cols=rest)))
    r = float(np.nanmean(rhos))
    rel = 2 * r / (1 + r)
    return {"n_annotators": n, "n_splits": len(rhos), "split_half_rho": r, "reliability": float(rel),
            "ceiling": float(np.sqrt(rel)) if rel > 0 else float("nan")}


def corpus_seed(seed: int, name: str) -> int:
    """Seed of a corpus's own bootstrap, fixed by its name, so a corpus gets
    the same replicates whichever other corpora are analysed with it."""
    return seed + zlib.crc32(name.encode("utf-8")) % 10_000


def describe(corpora: list, measures: list, n_boot: int = 10000, seed: int = 2026) -> dict:
    """Per-corpus estimates with their own two-way bootstrap (corpus_seed),
    and the pooled estimate (Fisher-z; annotators drawn jointly by code,
    seed + 100) when there are several corpora."""
    out = {"per_corpus": {}, "n_boot": n_boot, "seed": seed}
    for c in corpora:
        bs = bootstrap([c], measures, n_boot=n_boot, seed=corpus_seed(seed, c.name))
        point = point_estimates(c, measures)
        out["per_corpus"][c.name] = {
            m: {**point[m], "rho_ci95": interval(bs["rho"][:, 0, k]), "auc_ci95": interval(bs["auc"][:, 0, k])}
            for k, m in enumerate(measures)}
    if len(corpora) > 1:
        joint = bootstrap(corpora, measures, n_boot=n_boot, seed=seed + 100)
        out["pooled"] = {}
        for k, m in enumerate(measures):
            ns = [out["per_corpus"][c.name][m]["n"] for c in corpora]
            est = fisher_pool([out["per_corpus"][c.name][m]["rho"] for c in corpora], ns)
            dist = fisher_pool(joint["rho"][:, :, k], ns)
            out["pooled"][m] = {"rho": float(est), "rho_ci95": interval(dist), "n": int(sum(ns))}
        out["pooled_annotator_codes"] = joint["annotator_codes"]
    return out


def system_level(judged: Judged, measures: list, a: str = "improved", b: str = "taxogen") -> dict:
    """Mean over the judged items of builder a minus builder b, for people and
    for every measure, and whether each measure's sign matches the people's."""
    y = judged.target()
    ia, ib = judged.builder == a, judged.builder == b
    human = float(np.nanmean(y[ia]) - np.nanmean(y[ib]))
    rows = {"human": human}
    for m in measures:
        # for M7 (ranks within the corpus) this is a difference of mean ranks
        x = np.asarray(judged.measures[m], dtype=np.float64)
        d = float(np.nanmean(x[ia]) - np.nanmean(x[ib]))
        rows[m] = {"difference": d, "same_sign_as_people": bool(np.sign(d) == np.sign(human))}
    return rows
