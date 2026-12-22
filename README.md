# TaxoGen-Improved: taxonomy construction and taxonomy-guided recommendation

Reproducible experiments comparing TaxoGen (Zhang et al., KDD 2018), run by its
original code, with TaxoGen-Improved (SBERT document clusters found by UMAP +
HDBSCAN, BM25-cosine parent-child scoring) and further baselines. Taxonomies
are evaluated directly (automatic metrics, human judgments, Amazon category
paths where available) and downstream (product recommendation on Amazon
Reviews 2023).

The main results are produced by the commands below and written to
`outputs/<dataset>/`, together with the exact config, package versions, git
commit and sha256 of every input file (`outputs/<dataset>/runs/`).

## Data

The release
[`improved_taxogen_v1`](https://github.com/TranDucLongAIDHSPKTHY/taxogen_improved/releases/tag/improved_taxogen_v1)
has `improved_taxogen_v1_data.zip` attached: the taxonomies (seed-42 trees,
five seeds, and the added LLM and published-settings trees), the result files,
the frozen annotation batch with its answer key, and the anonymized annotations
(annotator codes only). Its `README.md` describes every folder. The raw
datasets are not included.

## Analysis plan

Commit [`86b3047`](https://github.com/TranDucLongAIDHSPKTHY/taxogen_improved/tree/86b304793cf6d4582d27f753e5f87012cb63ee19)
fixed the methods, tuning grids, selection rule, ablation grid, matched-size
comparison, statistical tests and dataset roles before the first test
evaluation, and every main test evaluation ran on it with no local changes.
It is a dated plan, not a registered protocol. A summary of the decision log
is `docs/NHAT_KY.md`; the full log, in Vietnamese, is the same file at that
commit. Later commits add the baselines under "Additional baselines", the
scripts under "Exploratory analyses" and a second study with its own dated
plan (`docs/META_EVAL_PLAN.md`, see "Second study"); otherwise they change only
documentation, comments, the wording of the annotation materials, tests, the
license and the ignore rules.

## Quick start (a few minutes, no downloads)

```bash
python -m venv .venv && .venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel     # old pip cannot install pyproject-only packages
pip install -r requirements-lock.txt && pip install -e . # exact verified environment (incl. spaCy model, BERTopic)
# or, direct dependencies only:
#   pip install -r requirements.txt && pip install -e . && python -m spacy download en_core_web_sm
#   pip install bertopic -c requirements.txt             # optional baseline; -c keeps numpy/torch pinned
python tools/taxogen_original/setup_original.py --python37 <path to python 3.7>   # see below
python -m pytest                                         # tests that need the original TaxoGen skip without it

python -m taxorec make-toy-data --config configs/toy.yaml
python -m taxorec all --config configs/toy.yaml          # whole pipeline on synthetic data
# -> outputs/toy/REPORT.md
```

The toy dataset only shows that the pipeline runs; its numbers mean nothing.

## Datasets

| dataset | role | config | data |
|---|---|---|---|
| Amazon Fashion | development | `configs/amazon_fashion.yaml` | `python -m taxorec download --config configs/amazon_fashion.yaml` |
| DBLP (TaxoGen release) | development | `configs/dblp.yaml` | `python -m taxorec download --config configs/dblp.yaml` (the [TaxoGen](https://github.com/franticnerd/taxogen) release from Google Drive, ~380 MB, sha256-verified) |
| Amazon Baby Products | evaluation, partly held out | `configs/baby_products.yaml` | `python -m taxorec download --config configs/baby_products.yaml` |

The design of TaxoGen-Improved was developed on the training and validation
documents of the two development datasets. In this version, nothing ran on Baby
Products until the method, its tuning grid and the selection rule were fixed.
It is only partly held out: an earlier feasibility phase tuned on another split
of it, without reading its test part, and those validation documents may
overlap the current test documents. Baby Products also has Amazon category
paths for almost every product, which serve as a silver-standard hierarchy
(`evaluation.gold`).

## Methods

Taxonomy construction (`taxonomy.methods`; every method sees the same corpus
and candidate vocabulary):

| name | method |
|---|---|
| `improved` | TaxoGen-Improved: the node's documents clustered by SBERT (UMAP + HDBSCAN); anchor terms by CaseOLAP; centred context-SBERT term vectors; children kept when the BM25-cosine relation score (Eq. 1) reaches tau |
| `taxogen` | TaxoGen by its original code (below), the main baseline |
| `hclus` | HClus: recursive Ward agglomerative clustering of word2vec term vectors (a baseline of the TaxoGen paper) |
| `hlda` | hierarchical LDA (nested Chinese restaurant process; tomotopy), a baseline of the TaxoGen paper |
| `sbert_kmeans` | SBERT term vectors + recursive spherical k-means, no relation scoring |
| `bertopic` | flat BERTopic topics (depth 1; reported at full size only) |
| `llm_topdown` | LLM top-down: Qwen3-14B proposes the subtopics of each node (see "Additional baselines") |

The ablation (`taxonomy.ablation`) crosses split (documents / terms) x
clusterer (HDBSCAN / k-means) x relation scorer (none / cosine / BM25 /
BM25-cosine) and adds single-factor variants (no UMAP, no anchors, no
long-tail attachment, no centring, term-only SBERT, word2vec, and the parent
described by its general terms instead of its top terms in Eq. 1).

Recommendation (`rec.models`): Popularity, ItemKNN, RP3beta and BPR-MF
(interactions only); Sem (SBERT on product metadata); Tax(X) (shared taxonomy
path); the fusions Sem+Tax(X), Sem+CF and Sem+Tax(Improved)+CF. Significance is
tested against Sem with a paired bootstrap over test users and Holm correction.

## The original TaxoGen

The `taxogen` baseline is the original code (commit 929a7534), run in its own
Python 3.7 environment. Set it up once (needs git, a Python 3.7 interpreter,
and gcc or `pip install ziglang`):

```bash
python tools/taxogen_original/setup_original.py --python37 <path to python 3.7>
# -> external/taxogen_original/ (code + original_code.patch: Python 3 syntax only; venv37)
```

`tools/taxogen_original/driver.py` calls the original functions with the
parameters as arguments. The original fixes no seed; the driver seeds its
k-means initialisations, and word2vec runs single-threaded
(`taxogen_original.threads: 1`), so the same seed gives the same taxonomy.
Tuning configurations and seeds run as `taxogen_original.workers` parallel
processes; the results do not depend on that number.

## Running the experiments

```bash
C=configs/amazon_fashion.yaml
python -m taxorec prepare-rec     --config $C   # split (train / valid / test), item embeddings
python -m taxorec prepare-corpus  --config $C   # review corpus WITHOUT held-out interactions
python -m taxorec tune-taxonomy   --config $C   # parameters built on train, chosen on val
python -m taxorec sensitivity     --config $C   # one parameter at a time around the tuned one (val)
python -m taxorec build-taxonomy  --config $C   # main taxonomies (seed 42)
python -m taxorec build-taxonomy  --config $C --all-seeds   # seeds 42, 0, 1, 2, 3, for mean +- std
python -m taxorec ablation        --config $C   # ablation grid x seeds, on test
python -m taxorec eval-taxonomy   --config $C   # automatic metrics on test, at matched size and full size (+ gold)
python -m taxorec make-human-eval --config $C   # blinded sheets + Google Forms input
python -m taxorec freeze          --config $C   # snapshot the batch BEFORE sending it out
python -m taxorec import-forms    --config $C --file export.csv   # keep raw export, convert
python -m taxorec analyze-human-eval --config $C
python -m taxorec human-eval-holm --config configs/dblp.yaml --config configs/amazon_fashion.yaml --config configs/baby_products.yaml
python -m taxorec run-rec         --config $C   # tuned on validation, tested once
python -m taxorec report          --config $C   # outputs/<dataset>/REPORT.md
python -m taxorec archive         --config $C   # zip + sha256 manifest for Zenodo
```

`bash tools/run_chain.sh <config> [--human-eval]` runs every step of one
dataset that needs no human input, in order (DBLP has no recommendation steps).
Any config value can be overridden from the command line, e.g.
`--set taxonomy.methods.improved.builder.tau=0.4`; the resolved config is
recorded in the run directory.

### Human evaluation

`make-human-eval` samples relation and term-intrusion items from the
taxonomies of `human_eval.methods`, pruned to the same size, with the same
number of items per depth for every method, and writes blinded sheets plus
`forms_<dataset>.csv`. `tools/google_forms/create_form.gs` builds the Google
Form from that file. The batch is frozen (`freeze`) before any link is sent;
`import-forms` keeps the raw export unchanged and converts it;
`analyze-human-eval` refuses to run on a batch that differs from the frozen
one or on answers that fail the integrity checks.

The instructions and the form are in English. The study used bilingual
(Vietnamese and English) versions, which are in commit `86b3047`;
`import-forms` still reads the exports of those forms.

### Additional baselines

After the main results, the LLM top-down baseline, TaxoGen with the published
DBLP settings (K = 5, delta = 0.25, seeds 42, 0, 1) and document coverage on
equal bases were added, with one more logged reading of the test documents
(`amendment-1`). The main tables were not rebuilt.

```bash
ollama pull qwen3:14b                     # Q4_K_M, runs on one 16 GB GPU
python tools/amendment1.py build-llm DATASET --seeds 42 0 1 2 3 --on build
python tools/amendment1.py eval           # the extra test reading; a second one is refused
```

At each node the model runs at temperature 0 and receives a one-line corpus
description, 100 sampled documents and the 300 most frequent candidate terms;
the prompt is in `src/taxorec/models/llm_topdown.py`. Constrained decoding
keeps every term among the candidates, and every request is cached in
`outputs/_llm_cache`. The method is not tuned, and it receives a corpus
description that the other methods lack.

`eval` also expects the published-settings DBLP trees, which
`python tools/exploratory/build_taxogen_paper_settings.py 42 0 1` builds on the
build documents (about 9 hours per seed with single-threaded word2vec).
`tools/amendment1.py calibrate-judge` repeats the check of the LLM judge, which
failed calibration, so no reported result uses it.

### Exploratory analyses

The scripts in `tools/exploratory/` produced the post hoc analyses quoted in
the paper. None of them reads the test documents: they use saved results,
saved taxonomies, the train and validation documents, or the collected
annotations. Run them from the repository root, e.g.
`python tools/exploratory/exploratory_ablation_factorial.py outputs/_exploratory`
(the usage line of each script gives its arguments).

| script | analysis | input |
|---|---|---|
| `exploratory_ablation_factorial.py` | regression effects of the factorial ablation | saved ablation rows |
| `exploratory_split_x_encoder.py` | document vs. term split crossed with SBERT vs. word2vec | builds on train, scores on val |
| `exploratory_kmeans_vs_hdbscan.py` | k-means vs. HDBSCAN at matched size | builds on train, scores on val |
| `exploratory_dblp_stability.py` | size and seed stability of the DBLP trees | saved trees, val; builds on train |
| `exploratory_npmi_decomposition.py` | where the NPMI gap between the two main methods comes from | saved trees, val |
| `exploratory_annotator_robustness.py` | relation-accuracy difference per annotator and leave-one-out | collected annotations |
| `exploratory_relation_protocol.py` | relation accuracy by level and by majority vote | collected annotations |
| `exploratory_tax_ties.py` | why taxonomy-only recommenders score zero | validation items |
| `exploratory_example_llm_node.py`, `exploratory_example_term_split_nodes.py` | example nodes quoted in the paper | saved trees, val |
| `pruning_depth.py` | levels removed when trees are pruned to the matched size | saved trees |
| `exploratory_meta_eval_offset.py` | relation measures of the two methods at the same verdict (second study, after its confirmatory run) | `outputs/_meta_eval/confirm.json`, answer keys |
| `exploratory_meta_eval_robustness.py` | second study, after its confirmatory run: bootstrap over parent groups, intervals for the method differences, paired rho(M7) - rho(Mk) | `confirm.json`, annotations, answer keys |
| `audit_meta_eval_recompute.py` | second study: independent recomputation of the point estimates and a repeat of the confirmatory computation, compared field by field with `confirm.json` | `confirm.json`, annotations, answer keys, build documents |
| `build_taxogen_paper_settings.py` | TaxoGen with the published DBLP settings | build documents (nothing scored) |

The annotations and answer keys are not in this repository, so the two
annotation scripts need them in `outputs/<dataset>/human_eval/`.

### Second study: automatic measures against human judgments

Do automatic measures predict whether people judge a parent-child relation
valid? The study reuses the frozen relation judgments and compares node
coherence (NPMI) with relation-aware measures (cross-level NPMI, document
subsumption, embedding similarity), item by item. Its dated plan is
`docs/META_EVAL_PLAN.md`: DBLP and Fashion are its development corpora and Baby
is held out. The plan and its code are commit `cbfb8d0` of this repository. They
were first pushed, with the same files, as commit `96f52f2` of
[improved_taxogen](https://github.com/TranDucLongAIDHSPKTHY/improved_taxogen/tree/96f52f2ec9e09e50dfde84715df98a17fdb810c4)
at 15:32:48 UTC on 16 December 2026, before the confirmatory run; the records
of that run name commit `96f52f2`.

```bash
python tools/meta_eval.py dev       # DBLP and Fashion only
python tools/meta_eval.py confirm   # the single run with Baby: primary tests and all secondary analyses
```

Both read the annotations and answer keys in `outputs/<dataset>/human_eval/`
(from the data package) and the build documents; neither reads test documents
or calls an LLM. `confirm` refuses to run on uncommitted code, on a commit that
is not on `origin/main`, or a second time, and records its run in
`outputs/baby_products/eval/meta_eval_access.json` before computing. Results:
`outputs/_meta_eval/<stage>.json` and `.md`.

## Reproducibility

* Every command runs with `PYTHONHASHSEED=0` (the CLI restarts itself with it
  when it is not set).
* Seeds: `seed` (main run), `seeds` (mean +- std), `taxonomy.split.seed`
  (document split, independent of the build seeds).
* The SBERT model is pinned to a commit; word2vec (gensim and the original
  word2vec.c) runs single-threaded; UMAP, HDBSCAN, k-means and hLDA are seeded.
* `requirements-lock.txt` is the exact environment the results were produced
  with (Python 3.10, Windows, CPU).

## Layout

```
configs/                 one YAML per dataset (+ shared _base_*.yaml)
src/taxorec/
  cli.py                 the `python -m taxorec <command>` entry point
  pipelines.py           one function per command; fixed output locations
  common.py              I/O, config loading, run records
  data.py                download, tokenization, phrases, Corpus, Amazon/DBLP loaders
  models/
    taxogen_improved.py  TaxoGen-Improved (the recursive builder; also sbert_kmeans, hclus, ablations)
    taxogen.py           TaxoGen by its original code (tools/taxogen_original/driver.py)
    hlda.py              hierarchical LDA
    bertopic_flat.py     flat BERTopic topics
    llm_topdown.py       LLM top-down baseline
    recommenders.py      Popularity, ItemKNN, RP3beta, BPR-MF, Sem, Tax, Hybrid fusions
  taxonomy/
    tree.py              Taxonomy data structure (+ validation, pruning, I/O)
    components.py        encoders, clustering, CaseOLAP ranking, BM25-cosine scoring
    evaluate.py          automatic metrics and item-to-path assignment
  human_eval.py          displayed terms, sampling, blinded sheets, integrity checks, statistics
  meta_eval.py           second study: relation measures, two-way bootstrap of correlations
  recommend.py           split, full-ranking metrics, tuning
  llm.py                 cached chat client (Ollama, OpenAI)
  llm_judge.py           LLM judge (failed calibration; not used for any result)
  stats.py               bootstrap, Holm, Wilson, Fleiss, Krippendorff
  toy.py                 synthetic smoke-test data
tests/                   pytest suite (runs on synthetic data)
tools/run_chain.sh       every step of one dataset, in order
tools/google_forms/      Apps Script that builds the annotation form
tools/taxogen_original/  set-up and driver of the original TaxoGen code
tools/amendment1.py      additions made after the main results
tools/exploratory/       post hoc analyses quoted in the paper
tools/meta_eval.py       second study (development and confirmatory runs)
docs/NHAT_KY.md          summary of the decision log
docs/META_EVAL_PLAN.md   dated plan of the second study
```

## Protocol choices that matter

* Same corpus and candidate vocabulary for every taxonomy method on a dataset.
* Documents are split once into train (20%), val (30%) and test (50%):
  construction parameters are built on train and chosen on val with a
  rule fixed before testing (mean rank over NPMI, subsumption and sibling overlap,
  with minimum size and term coverage), before any human judgment; final
  taxonomies are built on train + val; the test documents are read once, by
  eval-taxonomy and the ablation (a second reading is refused and every
  reading is logged), plus the `amendment-1` reading of the added baselines.
  Every word2vec model is trained on the documents its method is built from.
* Methods are compared at matched size (every taxonomy pruned to the smallest
  one's size, shallower and larger nodes first), for the automatic metrics and
  for the human-evaluation sample, with full-size numbers reported too, as
  mean +- std over 5 seeds.
* Automatic metrics and annotation items use each node's own top 10 terms;
  the terms shown to annotators are those 10 re-ranked by one shared,
  embedding-agnostic ranker (CaseOLAP), sampled with equal per-depth quotas.
* The builders reject a child identical to its parent; the output of the
  original TaxoGen and of hLDA is kept as it is, and such edges are counted
  (`n_degenerate_edges`).
* Annotator answers pass an integrity check before any statistics are computed;
  method differences use a two-way (item x annotator) bootstrap, Holm-adjusted
  over every dataset and task together.
* Item representations use product metadata only (no review text), and reviews
  of validation/test interactions are excluded from the taxonomy corpus.
* Interactions: users need >= 3 (train/valid/test), items have no minimum;
  5-core leaves nothing in Amazon_Fashion (2023 release).
* Recommendation hyper-parameters and fusion weights are tuned on the
  validation item only; the test item is scored once, over the full catalog,
  with pessimistic tie-breaking.

## License

The code of this repository is released under the MIT License (`LICENSE`).
It does not include the original TaxoGen code, whose repository has no license
file: `tools/taxogen_original/setup_original.py` downloads that code, and
`tools/taxogen_original/original_code.patch` holds only the lines changed for
Python 3, with their context. The datasets (Amazon Reviews 2023 and the DBLP
release of TaxoGen) are not redistributed and keep the terms of their sources.
