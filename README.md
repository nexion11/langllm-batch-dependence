# Batch Dependence in Multilingual Attribution of Frontier LLMs

Code, data, pre-registration and results for the paper *Batch Dependence in Multilingual Attribution of Frontier LLMs* (Aariv Bhalla, 2026; under workshop review). The pre-registered plans are in `docs/`; the main-study plan was approved on 2026-11-06, before any new essay was collected.

This is a follow-up to *Interpretable Multilingual Attribution of Frontier LLMs* (Erlikhman, Tarekegn and Juang, 2026; [LangLLM repo](https://github.com/adrian-erlikhman/LangLLM)). LangLLM's 21 style features and classifier are used unchanged; the only thing that varies is how the target language is normalized:

| Setting | Target-language statistics come from |
|---|---|
| none | nowhere: source-language statistics only, so one essay can be scored on its own |
| batch | all target-language test essays (LangLLM's setup) |
| reference | a separate, unlabeled set of target-language texts |

## Where each result in the paper comes from

| Paper | Script (in `src/`) | Output (in `results/`) |
|---|---|---|
| Reproduction of LangLLM's 48.6% transfer | `reproduce.py`, `features_new.py check` | `reproduction.json`, `reproduced_transfer_matrix.csv` |
| Table 2 (H1–H5), Sec. 4.1–4.4 (NP, RS, LB, AB) | `main_study.py` | `main_summary.json`, `main_report.md`, `main_accuracy.csv`, `main_imbalance.csv`, `main_clues.csv`, `main_length.csv` |
| Figures 1 and 2 | `main_figures.py` | `fig_main_reference_arms.png`, `fig_main_imbalance.png` |
| Sec. 4.1 prompt-disjoint check (47% vs. 48%) | `exploratory/r1_disjoint.py` | `exploratory_r1_disjoint.json` |
| Sec. 4.3 fixed-evaluation imbalance (48.3% to 45.9%) | `robustness.py` | `robustness_summary.json` (`R3b_imbalance_isolation`) |
| Sec. 4.5 embeddings (Table 4) | `embed.py`, `robustness.py` | `robustness_summary.json` (`E2b_embeddings_query_l2`) |
| Sec. 4.5 shorter texts (Table 5) | `short_texts.py`, `extra.py` | `extra_summary.json` (`E1_shorter_texts_R1`) |
| Sec. 4.5 labeled target essays | `exploratory/supervised.py` | `exploratory_labeled.json` |
| Appendix Table 6 and reference-sampling spread | `robustness.py` | `robustness_summary.json` (`R1_per_test_language`, `R1_reference_sampling_spread`) |
| Open-set pilot (AUROC 0.49), Limitations | `pilot.py` | `pilot_summary.json` |
| Pre-registration (plan and addenda 1–4) | | `../docs/main_study_plan.md`, `../docs/followup_plan.md`, `../docs/pilot_plan.md` |

## Layout

| Path | Contents |
|---|---|
| `docs/` | Pre-registered plans for the pilot, follow-ups and main study, with addenda 1–4 |
| `prompts/` | 12 new prompt schemas, 84 native prompts, the review log |
| `data/new/` | N1: 420 essays from the 5 LangLLM models. N2: 251 essays from Llama 3.1 8B, Mistral Small 3.2 24B and Qwen3 14B (raw API/Ollama records, including retries) |
| `data/human/` | N3: 588 Wikipedia excerpts (CC BY-SA 4.0, with title, page and revision IDs) |
| `data/features/` | Features for N1, N2, N3 and the truncated N1 essays |
| `src/` | Collection, features, analyses and figures |
| `results/` | Reports, summaries (JSON), tables and figures |

## Reproduce

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
sh scripts/fetch_langllm.sh                       # LangLLM data and extractor (not redistributed here)
cd src
../.venv/bin/python reproduce.py                  # LangLLM's transfer matrix, exactly
../.venv/bin/python pilot.py && ../.venv/bin/python followup.py
../.venv/bin/python features_new.py check         # extractor vs. LangLLM's features.csv
../.venv/bin/python main_study.py                 # NP, RS, LB, AB (R1-R4 in the code), H1-H5
../.venv/bin/python short_texts.py && ../.venv/bin/python embed.py && ../.venv/bin/python extra.py && ../.venv/bin/python robustness.py
../.venv/bin/python exploratory/r1_disjoint.py && ../.venv/bin/python exploratory/supervised.py
```

Stanza models for `features_new.py` are downloaded once into `vendor/langllm/stanza_resources_1.14/` (see `stanza.download`). Re-collecting essays needs an OpenRouter key in `.env` (N1) and Ollama (N2). The collected essays are already included.

## Credit

The essays, features, extractor and prompt-writing templates come from LangLLM and are used with Adrian Erlikhman's permission. LangLLM's essays and code are not redistributed in this repository.

## Analysis names

The paper renamed the four analyses. The code and result files keep the original names: R1 = NP (new prompts), R2 = RS (reference sources), R3 = LB (lopsided batches), R4 = AB (ablation).
