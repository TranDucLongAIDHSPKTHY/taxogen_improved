import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from taxorec.data import Corpus, DocStore
from taxorec.meta_eval import (PRIMARY, Judged, auc, bootstrap, combined_score, cross_npmi, describe,
                               embedding_similarity, fisher_pool, item_measures, majority, one_sided_p,
                               primary_tests, spearman, subsumption, system_level)
from taxorec.taxonomy.evaluate import npmi


@pytest.fixture(scope="module")
def small_corpus(tmp_path_factory):
    docs = [["apple", "fruit"], ["apple", "fruit", "pear"], ["apple"], ["pear", "fruit"],
            ["car", "wheel"], ["car"], ["wheel", "road"], ["road"]]
    path = tmp_path_factory.mktemp("meta") / "docs.txt"
    store = DocStore.write(path, docs)
    return Corpus.build(lambda: iter(store), min_df=1, max_df_ratio=1.0, docstore_path=path)


def test_cross_npmi_of_one_pair_is_the_pair_npmi(small_corpus):
    c = small_corpus
    for a, b in [("apple", "fruit"), ("apple", "car"), ("pear", "road")]:
        assert cross_npmi(c, c.ids([a]), c.ids([b])) == pytest.approx(npmi(c, c.ids([a, b])))
    # never co-occurring pairs score -1, as in the main metric
    assert cross_npmi(c, c.ids(["apple"]), c.ids(["car"])) == -1.0


def test_cross_npmi_is_symmetric_and_averages_pairs(small_corpus):
    c = small_corpus
    a, b = c.ids(["apple", "pear"]), c.ids(["fruit", "car"])
    assert cross_npmi(c, a, b) == pytest.approx(cross_npmi(c, b, a))
    pairs = [npmi(c, c.ids([x, y])) for x in ["apple", "pear"] for y in ["fruit", "car"]]
    assert cross_npmi(c, a, b) == pytest.approx(np.mean(pairs))
    assert np.isnan(cross_npmi(c, a, c.ids([])))


def test_subsumption_counts_documents(small_corpus):
    c = small_corpus
    # documents with apple or pear: 4; of those, with fruit: 3; documents with fruit: 3
    p_pc, p_cp = subsumption(c, c.ids(["apple", "pear"]), c.ids(["fruit"]))
    assert p_pc == pytest.approx(3 / 4) and p_cp == pytest.approx(3 / 3)
    p_pc, p_cp = subsumption(c, c.ids(["car"]), c.ids(["road"]))
    assert p_pc == 0.0 and p_cp == 0.0


def test_embedding_similarity_and_item_measures(synthetic_corpus, synthetic_encoder, hierarchy):
    terms, _ = hierarchy
    same = terms[("shoe", "alpha")][:3]
    assert embedding_similarity(synthetic_encoder, same, same) == pytest.approx(1.0, abs=1e-6)
    close = embedding_similarity(synthetic_encoder, same, terms[("shoe", "beta")][:3])
    far = embedding_similarity(synthetic_encoder, same, terms[("dress", "beta")][:3])
    assert close > far
    vals, missing = item_measures(synthetic_corpus, synthetic_encoder, same, terms[("shoe", "beta")][:3],
                                  terms[("shoe", "alpha")] + ["not_a_term"], top_k=10)
    assert missing == 1
    assert set(vals) == {"node_npmi", "shown_npmi", "clnpmi", "p_parent_child", "p_child_parent", "embed_sim",
                         "node_npmi_eps", "p_parent", "child_logdf", "lift"}
    assert all(np.isfinite(v) for v in vals.values())


def test_spearman_and_auc_match_reference():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 5, 40).astype(float)          # ties on purpose
    y = x + rng.normal(0, 2, 40)
    assert spearman(x, y) == pytest.approx(spearmanr(x, y).correlation)
    x[3] = np.nan                                     # undefined values are dropped
    ok = np.isfinite(x)
    assert spearman(x, y) == pytest.approx(spearmanr(x[ok], y[ok]).correlation)
    label = y > np.median(y)
    assert auc(x, label) == pytest.approx(roc_auc_score(label[ok], x[ok]))
    assert np.isnan(auc(x, np.ones(40, dtype=bool)))
    assert np.isnan(spearman([1, 1, 1, 1], [1, 2, 3, 4]))


def test_combined_score_averages_ranks_and_propagates_undefined():
    vals = {"clnpmi": np.array([0.1, 0.3, 0.2, np.nan]), "p_parent_child": np.array([3., 1., 2., 0.]),
            "embed_sim": np.array([0.5, 0.9, 0.7, 0.1])}
    out = combined_score(vals)
    assert np.isnan(out[3])
    assert out[:3] == pytest.approx([(1 + 3 + 1) / 3, (3 + 1 + 3) / 3, (2 + 2 + 2) / 3])


def _judged(n_items=40, n_ann=8, signal=1.0, seed=0, name="c"):
    """Votes driven by a latent item quality; `good` measures it, `noise` does not."""
    rng = np.random.default_rng(seed)
    quality = rng.normal(0, 1, n_items)
    prob = 1 / (1 + np.exp(-signal * 2 * quality))
    votes = (rng.random((n_items, n_ann)) < prob[:, None]).astype(float)
    votes[0, 0] = np.nan                              # a missing answer
    builder = np.array(["improved", "taxogen"] * (n_items // 2))
    measures = {"good": quality + rng.normal(0, 0.3, n_items), "noise": rng.normal(0, 1, n_items)}
    for m in ("node_npmi", "clnpmi", "p_parent_child", "embed_sim"):
        measures[m] = measures["noise"] if m == "node_npmi" else measures["good"] + rng.normal(0, 0.1, n_items)
    measures["combined"] = combined_score(measures)
    return Judged(name, [f"R{i:03d}" for i in range(n_items)], builder, np.array([2, 3] * (n_items // 2)),
                  votes, [f"A{j:02d}" for j in range(n_ann)], measures)


def test_target_ignores_missing_votes():
    j = _judged()
    expected = np.nanmean(j.votes, axis=1)
    assert j.target() == pytest.approx(expected)
    assert majority([0.5, 0.6, 0.4]).tolist() == [False, True, False]


def test_bootstrap_separates_signal_from_noise_and_is_reproducible():
    j = _judged()
    a = bootstrap([j], ["good", "noise"], n_boot=300, seed=1)
    b = bootstrap([j], ["good", "noise"], n_boot=300, seed=1)
    assert np.array_equal(a["rho"], b["rho"], equal_nan=True)
    good, noise = a["rho"][:, 0, 0], a["rho"][:, 0, 1]
    assert np.quantile(good, 0.025) > 0.3
    assert one_sided_p(good) < 0.01 and one_sided_p(noise) > 0.05


def test_joint_bootstrap_keeps_each_corpus_codes():
    j1, j2 = _judged(seed=1, name="a"), _judged(seed=2, name="b")
    j2.annotators = [f"B{k:02d}" for k in range(len(j2.annotators))]   # no shared annotators
    out = bootstrap([j1, j2], ["good"], n_boot=50, seed=0)
    assert out["rho"].shape == (50, 2, 1)
    assert len(out["annotator_codes"]) == len(j1.annotators) + len(j2.annotators)


def test_primary_tests_holm_and_conclusions():
    j = _judged(n_items=60, n_ann=9)
    res = primary_tests(j, n_boot=400, seed=0)
    rows = res["tests"]
    assert [r["hypothesis"] for r in rows] == [h for h, _, _ in PRIMARY]
    for r in rows:
        assert r["p_holm"] >= r["p_one_sided"]
        assert r["conclusion"] == "established"
    weak = primary_tests(_judged(n_items=20, n_ann=3, signal=0.0, seed=5), n_boot=200, seed=0)
    assert any(r["conclusion"] == "not established" for r in weak["tests"])


def test_fisher_pool_describe_and_system_level():
    assert fisher_pool([0.4, 0.4], [30, 60]) == pytest.approx(0.4)
    assert fisher_pool(np.array([[0.2, 0.6]]), [53, 53])[0] == pytest.approx(np.tanh(np.mean(np.arctanh([0.2, 0.6]))))
    j1, j2 = _judged(seed=1, name="a"), _judged(seed=2, name="b")
    d = describe([j1, j2], ["good", "noise"], n_boot=100, seed=0)
    assert set(d["per_corpus"]) == {"a", "b"} and set(d["pooled"]) == {"good", "noise"}
    lo, hi = d["pooled"]["good"]["rho_ci95"]
    assert lo <= d["pooled"]["good"]["rho"] <= hi
    s = system_level(j1, ["good"])
    assert isinstance(s["good"]["same_sign_as_people"], bool)


def test_smoothed_npmi_follows_gensim_convention(small_corpus):
    from taxorec.meta_eval import EPS, npmi_smoothed
    c = small_corpus
    ids = c.ids(["apple", "fruit", "car"])
    n = c.n_docs
    df = {t: sum(t in d for d in [["apple", "fruit"], ["apple", "fruit", "pear"], ["apple"], ["pear", "fruit"],
                                   ["car", "wheel"], ["car"], ["wheel", "road"], ["road"]]) for t in ["apple", "fruit", "car"]}
    joint = {("apple", "fruit"): 2, ("apple", "car"): 0, ("fruit", "car"): 0}
    vals = [np.log((joint[(a, b)] / n + EPS) / (df[a] / n * df[b] / n)) / -np.log(joint[(a, b)] / n + EPS)
            for a, b in joint]
    assert npmi_smoothed(c, ids) == pytest.approx(np.mean(vals))
    assert npmi_smoothed(c, c.ids(["apple"])) != npmi_smoothed(c, c.ids(["apple"]))   # nan for one term


def test_controls_and_lift(small_corpus):
    class Unit:
        def encode_terms(self, terms):
            return np.ones((len(terms), 2))
    c = small_corpus
    vals, _ = item_measures(c, Unit(), ["apple", "pear"], ["fruit"], ["apple", "pear", "fruit"], top_k=10)
    assert vals["p_parent"] == pytest.approx(3 / 8)
    assert vals["lift"] == pytest.approx((3 / 4) / (3 / 8))
    assert vals["child_logdf"] == pytest.approx(np.mean(np.log10([3, 2])))


def test_split_half_ceiling():
    from taxorec.meta_eval import split_half_ceiling
    rng = np.random.default_rng(0)
    quality = rng.random(30)
    agree = (quality[:, None] > 0.5).astype(float).repeat(6, axis=1)
    agree[:, ::2] = (quality[:, None] > 0.3).astype(float).repeat(3, axis=1)
    j = Judged("c", list(range(30)), np.array(["a", "b"] * 15), np.ones(30), agree, list("ABCDEF"),
               {"m": quality})
    res = split_half_ceiling(j)
    assert res["n_splits"] == 20 and 0 < res["reliability"] <= 1 and res["ceiling"] == pytest.approx(np.sqrt(res["reliability"]))
    noise = Judged("c", list(range(30)), np.array(["a", "b"] * 15), np.ones(30),
                   (rng.random((30, 6)) < 0.5).astype(float), list("ABCDEF"), {"m": quality})
    assert split_half_ceiling(noise)["reliability"] < res["reliability"]
