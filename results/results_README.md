# Results

One folder per experiment. Everything here was produced by the notebooks in [`../notebooks`](../notebooks).

| Folder | What it holds |
|---|---|
| `qwen2.5-0.5b/` | Qwen2.5-0.5B-Instruct: FP16, RTN, GPTQ (C4) |
| `qwen2.5-1.5b/` | Qwen2.5-1.5B-Instruct: FP16, RTN, GPTQ (C4), plus the pilot, the GPTQ diagnostic and the hand-sample files |
| `qwen2.5-3b/` | Qwen2.5-3B-Instruct: FP16, RTN, GPTQ (C4) |
| `qwen2.5-1.5b-mathcal/` | 1.5B GPTQ calibrated on GSM8K train; its 03 files compare all four 1.5B models |
| `summary/` | Notebook 05: math calibration and FP16 confidence by error type, all sizes |

## Files in each size folder

| File | From notebook | Content |
|---|---|---|
| `02_*_results.json` | 02 | perplexity (WikiText2, C4), quantization time, settings |
| `gen_<size>-<model>_<task>.jsonl` | 01 | every answer, with token log-probs |
| `gen_<size>-<model>_summary.json` | 01 | accuracy and generation settings |
| `03_results_*.json` | 03 | accuracy with 95% CI, flips, McNemar, overlap, AUROC, answer length |
| `03_harmful_flips_*.jsonl` | 03 | every harmful flip (input to the judge) |
| `03_per_question_*.csv` | 03 | right/wrong per question for every model |
| `04_judged_*.jsonl` | 04 | judge label and reason for each flip |
| `04_labels_*.jsonl` | 04 | final label per flip (judge or rule) |
| `04_results_*.json` | 04 | error-type counts, percentages, χ² test |

In `qwen2.5-1.5b/`, two judges are kept: `*_judge1` (facts, final) and `*_math_v2` (math, final).

TriviaQA is scored **leniently** in 03: an answer is correct if a gold alias appears as whole words in its first line.
