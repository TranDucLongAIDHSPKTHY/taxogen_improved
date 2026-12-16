# Analysis plan: automatic measures of topic-taxonomy quality against human relation judgments

This is the dated plan of a second study on the data of this repository. It was written on
2026-12-16 and pushed together with the analysis code (`tools/meta_eval.py`,
`src/taxorec/meta_eval.py`) before the code read the Baby judgments. It is a dated plan, not a
registered protocol. Nothing new is collected: the study reuses the frozen human judgments of the
main study.

## 1. Questions

Topic-taxonomy papers usually report node coherence (NPMI) as their automatic evidence of quality.
Coherence describes a node on its own; whether the node is a correct child of its parent is a
different property.

- **RQ1.** Does node coherence (NPMI) predict whether people judge a parent-child relation valid?
- **RQ2.** Do existing relation-aware measures (cross-level NPMI, document subsumption,
  parent-child embedding similarity) predict these judgments, and better than node coherence?
- **RQ3.** On each corpus, do the measures order the two taxonomy construction methods as people do?

## 2. Data

- The frozen relation items of the three corpora, without the attention checks: Baby 48, Fashion
  66, DBLP 50. Each item shows the top 5 terms of a child node and the best 5 terms of its parent
  that are not shown for the child. The items come from TaxoGen and TaxoGen-Improved trees pruned
  to the same size and are sampled per level. Every annotator judged every item, blinded.
- Exclusions exactly as in `analyze-human-eval` (attention checks): Baby relation drops one
  annotator, which leaves 9; DBLP and Fashion keep 10.
- Target of an item: the share of the kept annotators who answered that the relation is valid.
- The intrusion items (180) are used only descriptively (Section 6).

## 3. Roles of the corpora

- **DBLP and Fashion are the development corpora of this study.** A feasibility analysis on them
  (Appendix A) shaped the choice of measures and of the combined score.
- **Baby is held out for this study.** None of the measures M1 to M7 has been compared with the
  Baby judgments. The Baby judgments were used before for method-level accuracy, annotator
  robustness, the intrusion-difficulty analysis (intruder similarity against intrusion answers)
  and the LLM-judge calibration (LLM answers against relation answers, kappa about 0). A paper
  reporting this study states this.
- No test documents are read. Every measure uses the build documents (train + validation), the
  documents the trees and the shown terms come from.

## 4. Measures (fixed here)

| id | name in code | definition |
|---|---|---|
| M1 | `node_npmi` | NPMI of the child node's top 10 terms (the method's own ranking), as in the main automatic metric |
| M2 | `shown_npmi` | NPMI of the 5 child terms shown to annotators |
| M3 | `clnpmi` | cross-level NPMI: mean NPMI over all (shown child term, shown parent term) pairs; the two lists are disjoint by construction |
| M4 | `p_parent_child` | share of the documents containing any shown child term that also contain any shown parent term |
| M5 | `p_child_parent` | share of the documents containing any shown parent term that also contain any shown child term |
| M6 | `embed_sim` | cosine between the mean SBERT vectors (all-MiniLM-L6-v2, pinned revision 1110a24, as in `encoders.sbert`) of the shown child terms and of the shown parent terms |
| M7 | `combined` | mean of the within-corpus ranks of M3, M4 and M6, with no weights |

NPMI is scored as in `taxonomy/evaluate.py`: a pair that never co-occurs scores -1. A term
outside the vocabulary is dropped from that item's measures and counted. An item whose measure is
undefined is left out of the analyses of that measure and counted.

Controls and a robustness variant, for the secondary analyses only. They were added after the
feasibility analysis of Appendix A and before this plan was pushed; their development values are in
Appendix A.

| name in code | definition | why |
|---|---|---|
| `node_npmi_eps` | M1 with gensim's smoothing, log((p_ij + e) / (p_i p_j)) / -log(p_ij + e), e = 1e-12 | the conclusion on node coherence should not depend on how pairs that never co-occur are scored |
| `p_parent` | share of all documents containing any shown parent term | M4 can be high only because the parent terms are common |
| `child_logdf` | mean log10 document frequency of the shown child terms | people may favour common child terms |
| `lift` | M4 divided by `p_parent` | subsumption corrected for how common the parent terms are |

There is no LLM judge (M8). The earlier calibration of the local judge (Qwen3-14B answered "no" to
almost every relation item, kappa about 0) is reported as it is. The GPU of this machine was in
use for other work when this plan was written; any LLM judge run later is exploratory.

## 5. Primary analysis (confirmatory, Baby only)

- **H1, H2, H3:** Spearman rho between the target and M3, M4 and M6, respectively, is above 0.
- **H4:** rho(M7) minus rho(M1) is above 0.
- Spearman rho is the Pearson correlation of average ranks (ties share a rank).
- Uncertainty: two-way bootstrap with 10,000 replicates and seed 2026. In each replicate the
  items are resampled within method, the annotators are resampled, and the target is recomputed.
  The one-sided p-value is (number of replicates at or below 0 + 1) / (replicates + 1). Holm
  adjustment over H1 to H4 at alpha 0.05.
- A hypothesis that is not rejected reads "not established", never "no relation".

## 6. Secondary analyses (labelled as secondary in a paper)

- Per-corpus rho with a 95% percentile interval for M1 to M7 on all three corpora. Each corpus has
  its own two-way bootstrap, whose seed is fixed by the corpus name, so a corpus gets the same
  interval in every run.
- Pooled rho over the three corpora: the mean of Fisher-z values weighted by n - 3, back-
  transformed. Its interval comes from a bootstrap that draws annotator codes jointly across the
  corpora, since the same people may have judged several corpora. A paper states that DBLP and
  Fashion shaped the measures.
- Node coherence: a paper says "no useful agreement" only if the pooled 95% interval of rho(M1)
  lies below 0.30, our smallest correlation of interest. Otherwise it reports the estimate only.
- The controls and the robustness variant of Section 4, per corpus and pooled.
- Noise ceiling of each corpus: Spearman rho between the targets of two halves of the annotators
  (floor(n/2) and the rest), averaged over every such split, stepped up with Spearman-Brown; the
  highest rho a measure can reach is about the square root of this reliability.
- AUC of each measure for the majority label (more than half of the annotators judged the relation
  valid; a tie counts as not valid).
- rho within each method and within each level (levels with at least 5 items in a corpus).
- System level (RQ3): for each corpus and measure, the mean over the judged items of
  TaxoGen-Improved minus TaxoGen, set beside the same difference for people. Descriptive only
  (2 methods x 3 corpora).
- Intrusion: rho between item accuracy and the NPMI of the shown node terms and of the node's top
  10 terms. Descriptive; the accuracy is close to its ceiling.

Anything not listed here is exploratory and is labelled so.

## 7. Order of work and safeguards

1. Feasibility on DBLP and Fashion (Appendix A).
2. `python tools/meta_eval.py dev`: the analysis code on DBLP and Fashion only (Appendix B).
3. This plan and the code are committed and pushed to `origin/main`.
4. `python tools/meta_eval.py confirm` reads the Baby judgments once. It refuses to run on
   uncommitted code, on a commit that is not on `origin/main`, or a second time, and records the
   run (time, commit) in `outputs/baby_products/eval/meta_eval_access.json` before computing.
5. If a programming error is found after step 4, it is fixed and logged in `docs/NHAT_KY.md`, and
   the results before and after the fix are both reported.

## Appendix A. Feasibility analysis (2026-12-16, development corpora only)

The analysis that shaped this plan: Spearman rho with the share of "valid" votes, with 95%
intervals from an item-only bootstrap (5,000 replicates, stratified by method).

| measure | DBLP (50 items) | Fashion (66) | both, one rho over 116 items |
|---|---|---|---|
| M1 node NPMI | -0.13 [-0.40, 0.16] | -0.04 [-0.27, 0.19] | -0.11 [-0.28, 0.06] |
| M2 shown-term NPMI | -0.07 [-0.37, 0.24] | 0.06 [-0.19, 0.31] | -0.02 [-0.21, 0.18] |
| M3 cross-level NPMI | 0.61 [0.40, 0.76] | 0.33 [0.11, 0.53] | 0.41 [0.26, 0.55] |
| M4 P(parent given child) | 0.71 [0.54, 0.82] | 0.38 [0.15, 0.57] | 0.53 [0.40, 0.65] |
| M5 P(child given parent) | 0.43 [0.20, 0.62] | 0.50 [0.30, 0.66] | 0.46 [0.32, 0.59] |
| M6 embedding similarity | 0.64 [0.46, 0.77] | 0.29 [0.08, 0.49] | 0.47 [0.33, 0.59] |

The combined score takes one measure from each family of relation measures in the literature:
cross-level NPMI (M3), subsumption in the direction of Sanderson and Croft, where the parent
subsumes the child (M4; M5 is its converse), and embedding similarity (M6). Two combinations were
tried, each the mean of within-corpus ranks: M4 with M6, and M3 with M4 and M6. Both gave rho 0.76
on DBLP and 0.39 on Fashion; we kept the one with all three families. Nothing else was tried.

The intrusion items of DBLP and Fashion (128) had a mean accuracy of 0.91, half of them were
answered correctly by every annotator, and their rho with node NPMI was -0.04.

After these results, and before the plan was pushed, we looked at the controls of Section 4 and at
the reliability of the target on the same two corpora (rho on DBLP, Fashion): M1 with gensim
smoothing -0.08, 0.11; `p_parent` 0.37, -0.15; `child_logdf` 0.01, -0.06; `lift` 0.43, 0.58.
Split-half reliability of the target after Spearman-Brown: 0.89 and 0.88 (2,000 random splits).

## Appendix B. Development run of the analysis code (`dev`)

`python tools/meta_eval.py dev` with the code of this commit: the same point estimates as Appendix
A, with two-way bootstrap intervals (10,000 replicates). Pooled: Fisher z over the two corpora.

| measure | DBLP (50 items) | Fashion (66) | pooled |
|---|---|---|---|
| M1 node NPMI | -0.13 [-0.41, 0.18] | -0.04 [-0.30, 0.21] | -0.08 [-0.27, 0.11] |
| M2 shown-term NPMI | -0.07 [-0.39, 0.24] | 0.06 [-0.20, 0.33] | 0.01 [-0.20, 0.21] |
| M3 cross-level NPMI | 0.61 [0.35, 0.75] | 0.33 [0.06, 0.54] | 0.46 [0.26, 0.59] |
| M4 P(parent given child) | 0.71 [0.46, 0.81] | 0.38 [0.12, 0.58] | 0.55 [0.36, 0.65] |
| M5 P(child given parent) | 0.43 [0.13, 0.63] | 0.50 [0.23, 0.67] | 0.47 [0.26, 0.60] |
| M6 embedding similarity | 0.64 [0.41, 0.78] | 0.29 [0.05, 0.51] | 0.46 [0.28, 0.59] |
| M7 combined | 0.76 [0.54, 0.85] | 0.39 [0.14, 0.59] | 0.58 [0.39, 0.69] |
| M1 with gensim smoothing | -0.08 [-0.37, 0.23] | 0.11 [-0.15, 0.35] | 0.03 [-0.17, 0.22] |
| `p_parent` | 0.37 [0.07, 0.58] | -0.15 [-0.37, 0.11] | 0.08 [-0.11, 0.26] |
| `child_logdf` | 0.01 [-0.30, 0.28] | -0.06 [-0.30, 0.19] | -0.03 [-0.22, 0.15] |
| `lift` | 0.43 [0.16, 0.63] | 0.58 [0.35, 0.72] | 0.52 [0.34, 0.63] |

Noise ceiling (every split, Spearman-Brown): reliability 0.90 (DBLP) and 0.88 (Fashion), ceiling
0.95 and 0.94.
