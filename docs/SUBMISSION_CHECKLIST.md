# Submission checklist

The requirements of `docs/AI2210 - Project.pdf` (sections 4, 6, 7.6 and 9), one by one, with the evidence
in this repository. Status: **done**, **check** (done, but something needs attention), **open** (not in
the repository yet). Checked on 2026-11-09 against tag `v1.0-final` and the commits after it.

## Flags first

| # | What | Why it matters | Status |
|---|---|---|---|
| F1 | **The written report (PDF) is not written yet.** Numbers and figures are ready: `REPORT_NUMBERS.md`, `results/tables/report_*`, `results/figures/`. | §6 deliverable 1 | open |
| F2 | **Error analysis of the final model.** §4.3 asks for "an error analysis of the final model", the ensemble E169. Notebook 06 section 6 now analyses E169's CV predictions (per class, rare and warning/check events, last event, worst 1%, calibration) and compares it fold-paired with the seed-averaged GRU E148 per class (DECISIONS #55; `REPORT_NUMBERS.md` §10). | §4.3 | done |
| F3 | **The repository is private.** The teaching team needs access, and the URL must be submitted. | §6 | open |
| F4 | **Team size.** The spec asks for 2–3 students; DECISIONS #1 records a solo project to be confirmed with the instructor. | §7.1, §9 | check |
| F5 | **AI-use disclosure** is left to the owner (DECISIONS #14). | §8.1 | check |
| F6 | **Running without Slurm.** The two chain modes need a Slurm cluster; elsewhere `./run_all.sh` / `./run_all.sh final` run the same stages in one process, and the sequence models need a GPU to finish in reasonable time. The README says so. | §7.6 | check |
| F7 | **The fresh-clone reproduction** (`--mode final` from tag `v1.0-final`): see `NIGHT_REPORT_2.md` §3 for the result. | §7.6 | see report |

## Section 4: project requirements

| Requirement | Evidence | Status |
|---|---|---|
| **4.1** Investigate representations; explain the most important features, why they should help, and their effect on validation | 8 feature groups (`src/features.py`); add-one and remove-one ablations E015–E030 (`report_2_lgbm_ablations.csv`): recency −0.188 added / +0.043 removed, counts −0.137 / +0.012, lags −0.126 / +0.003; EDA motivation in `notebooks/01_eda.ipynb` (`eda_summary.json`: information beyond the current event, n-gram orders) | done |
| **4.1** Discuss features or transformations that did not help | missing flags (E022, E030: ≈ 0); position (E016, E024); LightGBM features in the GRU (E083: +0.0009, 2/5); training only on prefix ≥ 30 (E031, #8b) | done |
| **4.2** At least three genuinely different approaches: one shallow/classical, two deep | LightGBM (E056), GRU (E082), Transformer (E113 round 1, E146 round 2); plus three spec baselines | done |
| **4.2** Explain how they use the data, how they differ, why chosen, strengths and limitations | DECISIONS #9, #24–#26, #38; `docs/ORAL_PREP.md` §5; `docs/CODE_TOUR.md` | done (report to write) |
| **4.3** Tune main hyperparameters with a consistent validation procedure | 24-trial random searches ranked by the inner split: LightGBM E032–E055, GRU E058–E081, Transformer E089–E112 and E122–E145 (#20, #27, #38, #46) | done |
| **4.3** Keep a record of important experiments | `experiments/experiment_log.csv` (171 rows), `experiments/runs/<id>.json` with config, per-fold scores, commit and Slurm job | done |
| **4.3** Controlled experiments isolating important choices | feature-group ablations E013–E031; GRU ablations E083–E088; Transformer ablations E114–E119 (`report_4_seq_ablations.csv`); seed averaging E147–E150, E170–E171; ensemble checks E151–E169 | done |
| **4.3** Error analysis of the final model | `notebooks/06_error_analysis.ipynb`: GRU E082 (per class, confusions, position, gap, worst examples, vs LightGBM) and, in section 6, the final ensemble E169 (per class, last event, worst examples, calibration, vs the seed-averaged GRU E148) | done |
| **4.4** Autoregressive generation from held-out prefixes, multiple continuations, not greedy | E120 generator; ancestral sampling at T = 1; 1,300 fold-0 prefixes × 10 rollouts × 30 events (`src/generate.py`, #35, #41) | done |
| **4.4** Reduced event/time model allowed when measurements are unavailable | events + log gaps only (E088's inputs); event head vs E088 in `report_6_generator_event_heads.csv` | done |
| **4.4** At least three diagnostics, including one sensitive to ordering: marginal, sequential, diversity/memorisation, timing | `src/generation_eval.py`: marginal JS; bigram/trigram JS, transition L1; distinct-n, duplicate rate; verbatim n-grams, longest match; log-gap and burst-length W1; against real-vs-real and a transition sampler (`report_6_generator_diagnostics.csv`) | done |
| **4.4** Report: procedure and sampling, number and length of continuations, representative examples, compact table/figure, discussion of failures, diversity and memorisation | `REPORT_NUMBERS.md` §5–§8; `report_6_generation_examples.md`; `report_6_generator_diagnostics.png`; `GENERATION_NOTES.md` (100-event stress test, 9 failure modes) | done (report to write) |
| **4.4** Presentation: at least one rollout and the main diagnostics | `results/figures/presentation/rollout_*.png` (3 systems), `generator_diagnostics.png` | done |

## Section 6: deliverables

| Requirement | Evidence | Status |
|---|---|---|
| Written report as a PDF | – | open (F1) |
| Git repository URL; teaching team has access | `https://github.com/dondurmaB/FinalProjectAI2210` (private) | open (F3) |
| All code to reproduce the reported results and analyses | `src/`, `notebooks/`, `run_all.sh`, `jobs/`, `configs/`; `--mode full` reproduced every CV number to within 2e-8 (DECISIONS #53) | done |
| A short README | `README.md` | done |
| A dependency file | `requirements.txt` (pinned; torch 2.9.1 for the cluster's CUDA 12.8) | done |
| The experiment log or results table used in the report | `experiments/experiment_log.csv`; `results/tables/report_*.csv` | done |

## Section 7.6: code and reproducibility

| Requirement | Evidence | Status |
|---|---|---|
| Run preprocessing, features, training/evaluation and reported rollouts from the project data | `./run_all.sh` or `python3 jobs/run_all_chain.py --mode full` (includes the generator, `generation_eval` and `generation_stress`); `--mode final` for the final predictions only | done |
| Reproduces the reported final results and predictions without hidden manual steps | only manual step: placing the CSVs in `data/` (README "Data"); checksums verified by the first stage; full-mode rerun matched (#53); fresh-clone `--mode final` (F7) | done / see F7 |
| Organised, readable code; dependencies documented | `docs/CODE_TOUR.md`; module docstrings; suggestions in `docs/CODE_REVIEW.md` | done |
| Important experiments traceable to an experiment log or results table | every number in `REPORT_NUMBERS.md` names its E-id or table; run JSONs record commit, host and Slurm job (commit hashes updated after the history rewrite) | done |
| Repository contains notebooks/source, README, dependency file, experiment log | see §6 above | done |
| Learned preprocessing fitted on the training part of the local split only | `StepNormaliser` fitted on inner-train systems (`src/seq_data.py`, #26); temperatures and ensemble weights on the inner split (#17, #47); LightGBM uses no fitted preprocessing; fixed vocabularies | done |
| No future information in a prediction | features from rows ≤ t (`tests/test_no_leakage.py`); causal sequence models (`tests/test_seq_model.py`) | done |

## Section 9: final checklist

| Item | Evidence | Status |
|---|---|---|
| Three genuinely different approaches, including shallow/classical and deep | §4.2 above | done |
| The report demonstrates and evaluates the important feature/representation choices | ablation tables ready (`report_2`, `report_4`) | open (F1) |
| Main tuning decisions and controlled experiments documented | `DECISIONS.md` #17–#54; experiment log | done |
| Final results in multiclass log loss, with development on a local validation procedure | 5-fold grouped CV at test-like cutoffs (#8); test scored once: ensemble 1.4414 (`test_scores.csv`) | done |
| Generative analysis: multiple rollouts from held-out prefixes, ≥ 3 complementary diagnostics, discussion of diversity, ordering and failure modes | §4.4 above | done |
| Repository reproduces final results and generated-sequence analyses; README, dependency file, experiment log | §6, §7.6 above | done |
| Report complete and repository URL submitted | – | open (F1, F3) |
| Every team member prepared for presentation and oral questions | `docs/ORAL_PREP.md`, `docs/CODE_TOUR.md`, `results/figures/presentation/` | check (F4) |

## Also checked (section 8.2)

| Requirement | Evidence | Status |
|---|---|---|
| No pretrained models, embeddings or external learned APIs; no external data | all models trained from scratch (`README.md` "Rules we follow"); fixed vocabularies from the data description | done |
