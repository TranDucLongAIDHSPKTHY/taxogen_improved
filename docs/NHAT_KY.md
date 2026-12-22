# Decision log (summary)

Decisions, rule changes and readings of the test documents, by date. This summary was written on
2026-11-04, after the results were known. The entries up to the design freeze (2026-10-29) condense
the full log, `docs/NHAT_KY.md` at commit
[`86b3047`](https://github.com/TranDucLongAIDHSPKTHY/taxogen_improved/blob/86b304793cf6d4582d27f753e5f87012cb63ee19/docs/NHAT_KY.md)
(in Vietnamese); where the two differ, the full log prevails.

## 2026-10-29 — Set-up

- The codebase was rebuilt from the code of the feasibility phase (not public; no data, results or
  documents of that phase are included).
- Data: Amazon Fashion, Amazon Baby Products and DBLP (the TaxoGen release); sha256 is checked on
  download and on reading.
- `taxogen` runs the original code (commit 929a7534) with two changes: a child label that CaseOLAP
  removes from the node's keywords takes its vector from the node's full `embeddings.txt` (the
  original code fails with a KeyError); `min_term_coverage: 0`, because the original code keeps only
  10 terms per node.
- Added baselines: `sbert_kmeans`, `bertopic`.

## 2026-10-29 — Dataset roles

- Development: Fashion and DBLP. Both were used in the feasibility phase; the design of `improved`
  was revisited on their train and validation documents.
- Baby Products: no step runs on it until the design is frozen. The feasibility phase tuned on Baby
  with the validation part of an earlier split; the Baby test documents were never read.
- The documents are split again with a separate seed, `taxonomy.split.seed: 2026` (previously 42),
  because the test documents of the earlier split were seen in the feasibility phase.
- Baby: `evaluation.gold: true` (18,925 of the first 20,000 products have a category path; Fashion
  0 of 20,000).
- `rec.taxonomy_top_k` and `evaluation.assign_top_k`: 20 → 10, because the original TaxoGen keeps
  only 10 terms per node.

## 2026-10-29 — Original TaxoGen: deterministic for a seed

The original code and its algorithm are unchanged; every change is in `driver.py` and
`models/taxogen.py`.

- numpy and random are seeded before `recur` (the k-means of spherecluster uses the global RNG).
- word2vec runs single-threaded (`taxogen_original.threads: 1`, previously 20), because
  multi-threaded word2vec.c is not deterministic; two single-threaded runs are byte-identical. This
  is about 6 to 7 times slower, which parallel processes (`workers`) offset; the results do not
  depend on the number of processes.
- `PYTHONHASHSEED=0` for child processes. The global embedding is shared by all seeds on the same
  documents, so the standard deviation over seeds reflects only the k-means initialization.
- A child identical to its parent in the output of the original code is kept as it is and counted
  in `n_degenerate_edges`. Annotation rule, fixed before any sheet existed: such edges are sampled
  like any other edge.

## 2026-10-29 — Review before the full runs

Before any reading of the test documents and before any annotation sheet.

- Annotation sheets: each node is cut to its method's own top 10 terms before one shared CaseOLAP
  ranker reorders them (previously, the displayed terms of `improved` were chosen from a much larger
  pool).
- DBLP: the word2vec embedding of the release is dropped, as it was trained on every title,
  including the test documents.
- The CLI restarts itself with `PYTHONHASHSEED=0`. The `human_eval.force` config key is removed;
  only the `--force` command-line option remains, and it is logged.
- Added baselines: `hclus` (k ∈ {3, 4, 5, 6, 8}) and `hlda` (eta ∈ {0.05, 0.1, 0.2} × gamma ∈
  {0.1, 1.0}), with the same selection rule and the same matched-size comparison; RP3beta and Sem+CF
  (the control of Sem+Tax(Improved)+CF). Annotators judge only `improved` and `taxogen`.
- Preprocessing: phrases made of one repeated word (`wallet_wallet`) are removed, for every method
  alike.

## 2026-10-29 — Design of `improved` revisited (Fashion, DBLP; train and validation)

- Amazon candidate terms are nouns or noun-headed phrases (`noun_headed: true`), because pilot
  sheets had nodes made only of praise and colour adjectives. Fashion keeps 10,548 terms (2,870
  phrases).
- Every node records all candidate children and their relation scores (`relation_summary`).
- The hypothesis that the relation filter removes only small children is not confirmed.
  `relation_profile: top` is kept; the `general` option becomes an ablation variant.
- The constraint `min_nodes: 50` excludes every Fashion configuration with frac 0.02 (36 to 49
  nodes, NPMI 0.03 to 0.10).

## 2026-10-29 — `min_nodes` 50 → 45; design freeze

- `min_nodes: 45` for every dataset, decided after seeing the Fashion validation results: the floor
  of 50 selects a configuration with NPMI −0.012 (58 nodes), the floor of 45 selects divisor 40,
  frac 0.02, tau 0.3 (46 nodes, NPMI 0.057). DBLP does not change (54 nodes). The paper reports this
  decision.
- Design freeze: the method, baselines, tuning grids, selection rule, ablation and evaluation
  protocol are `configs/` and the code at commit `86b3047`. From here on nothing is changed in
  response to results; any programming error is logged together with the results before and after
  the fix. Baby runs for the first time after this entry.

## 2026-10-29 to 2026-11-03 — Full runs and the test readings of the main steps

- Fashion and DBLP were rerun after running out of memory at the tuning step; the corpora were
  prepared again with the same numbers of documents and terms. DBLP reran the original TaxoGen with
  fewer parallel processes. Every rerun took place before the first test reading of that dataset.
- Each step read the test documents exactly once, on commit `86b3047` with no local changes: Baby
  on 30 October, Fashion on 31 October, DBLP on 3 November (ablation, then eval-taxonomy).

## 2026-11-03 — LLM baseline

- The LLM top-down baseline uses Qwen3-14B, run locally (Ollama).

## 2026-11-04 — Documentation and comments

- README: Baby is only partly held out, because the feasibility phase tuned on the earlier split and
  those validation documents may overlap the current test documents.
- Decorative separator lines are removed from the comments, and the comments no longer describe the
  selection rule as registered in advance; the logic is unchanged (syntax trees compared with
  `86b3047`). The exploratory analysis scripts are added in `tools/exploratory/`.
- MIT license (`LICENSE`).
- This log, the annotation instructions and the Google Form text are now in English. The study used
  bilingual (Vietnamese and English) versions, which are in commit `86b3047`.

## 2026-11-04 — Data release

- `improved_taxogen_v1_data.zip` is attached to release `improved_taxogen_v1`: taxonomies, result
  files, the frozen annotation batch with its answer key, and the annotations with annotator codes
  only (no names, no submission times), published with the annotators' agreement. The human
  evaluation results are reproduced exactly from the package.

## 2026-12-16 — Second study: automatic measures against the human relation judgments

- Question: do automatic measures predict whether people judge a parent-child relation valid? The
  study compares node coherence (NPMI) with relation-aware measures (cross-level NPMI, document
  subsumption, embedding similarity), item by item, on the frozen human judgments; nothing new is
  collected. Plan: `docs/META_EVAL_PLAN.md`; code: `tools/meta_eval.py`, `src/taxorec/meta_eval.py`.
- DBLP and Fashion are the development corpora of this study: a feasibility analysis on them
  shaped the measures and the combined score (Appendix A of the plan). Baby is held out: none of the
  plan's measures had been compared with its judgments. The Baby judgments were used before for the
  main analyses, the intrusion-difficulty analysis and the LLM-judge calibration.
- No LLM judge: the GPU was in use for other work; the earlier calibration is reported as it is.
- The plan and the code are pushed before `tools/meta_eval.py confirm` reads the Baby judgments;
  that run happens once and is recorded in `outputs/baby_products/eval/meta_eval_access.json`.

## 2026-12-16 — Second study: the confirmatory run on Baby

- `python tools/meta_eval.py confirm` ran once, from 22:33:13 to 22:43 local time (UTC+7), on commit
  `96f52f2` (clean tree, on `origin/main`; GitHub `pushed_at` 15:32:48 UTC, 25 seconds before the
  run started). Not forced; exit code 0. Access record:
  `outputs/baby_products/eval/meta_eval_access.json`; results: `outputs/_meta_eval/confirm.json`
  and `confirm.md`.
- Primary tests on Baby (48 relations, 9 annotators; one-sided bootstrap, Holm over four): H1
  rho(M3) 0.49 [0.18, 0.66], p_Holm 0.0024; H2 rho(M4) 0.31 [0.04, 0.55], p_Holm 0.0144; H3
  rho(M6) 0.62 [0.31, 0.77], p_Holm 0.0004; H4 rho(M7) - rho(M1) 0.57 [0.22, 0.84], p_Holm 0.0024.
  All four established.
- Node NPMI: pooled rho -0.05 [-0.22, 0.11]; the upper bound is below 0.30, so the plan's
  criterion for "no useful agreement" is met.
- Secondary: at the system level, M1, M2, M3, M4 and M7 ordered the two methods against the
  annotators on Baby; M6 agreed on all three corpora (its overlap with the relation filter of
  TaxoGen-Improved is stated in the paper).
- Exploratory, after the run: `tools/exploratory/exploratory_meta_eval_offset.py` compares the
  relation measures of the two methods at the same majority verdict, and prints the example
  relations quoted in the paper. On Baby, cross-level NPMI is lower for TaxoGen-Improved at the
  same verdict; on Fashion and DBLP the offset runs the other way.

## 2026-12-17 — Second study: reproduction audit and exploratory robustness checks

Both scripts read the Baby judgments again; each read is recorded first in
`outputs/baby_products/eval/exploratory_access.json`. The confirmatory stage was not run again and
its access record was not touched.

- `tools/exploratory/audit_meta_eval_recompute.py` (05:57–06:08 local time, commit `96f52f2` plus
  uncommitted exploratory scripts): (1) recomputes 107 point estimates with independent code
  (scipy, scikit-learn, own Fleiss' kappa); largest gap to `confirm.json` 1.5e-16. (2) repeats the
  whole confirmatory computation with the same functions and seeds; 4,139 of 4,140 fields identical,
  the remaining one a tuple-versus-list form of the same integrity warning, no numeric difference.
  Results: `outputs/_exploratory/META_EVAL_AUDIT.md` and `meta_eval_audit.json`.
- `tools/exploratory/exploratory_meta_eval_robustness.py` (06:02, new seeds 2526, 2726, 2926;
  10,000 replicates; not in the plan): (A) bootstrap over parent groups (Baby 48 relations in 27
  groups, Fashion 66 in 26, DBLP 50 in 21): H1 to H4 stay established (p_Holm 0.0057, 0.0192,
  0.0016, 0.0057); pooled node NPMI 95% interval [-0.19, 0.09]. (B) intervals for the method
  differences: people Baby +0.194 [-0.03, 0.42], DBLP +0.232 [-0.00, 0.46], Fashion +0.291
  [0.12, 0.46]; cross-level NPMI on Baby -0.229 [-0.40, -0.05]. (C) paired rho(M7) - rho(Mk),
  pooled: M3 +0.12 [0.03, 0.19], M4 +0.10 [0.01, 0.19], M5 +0.11 [-0.01, 0.24], M6 +0.07
  [-0.03, 0.17]; on Baby M7 - M6 -0.03 [-0.19, 0.17]. Results:
  `outputs/_exploratory/META_EVAL_ROBUSTNESS.md` and `meta_eval_robustness.json`.
- `pytest -q`: 102 passed. SHA-256 of the raw data files recomputed: identical to the recorded
  hashes, and the DBLP files to the hashes in `src/taxorec/data.py`.

## 2026-12-22 — Repository: taxogen_improved

- The project repository is now https://github.com/TranDucLongAIDHSPKTHY/taxogen_improved. The
  history was moved from improved_taxogen with the same files, authors and dates; one line was
  removed from the messages of two commits, which changed their ids: `96f52f2` is `cbfb8d0` here
  and `83fa296` is `cece4d7`. The other commits and the tag `improved_taxogen_v1` are unchanged.
- The entries above, `meta_eval_access.json` and `confirm.json` name `96f52f2`, the commit the
  confirmatory run used. Its push time (15:32:48 UTC on 16 December 2026) is recorded by GitHub in
  improved_taxogen, which stays public.
- Release `improved_taxogen_v1` was created here with the same `improved_taxogen_v1_data.zip`
  (SHA-256 `0080f647aeaecf041d14a76c7c7c3d099a3a366e61e593aacc1d1ff1a4117cf1`); the README links
  to it.
