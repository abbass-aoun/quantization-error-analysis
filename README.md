# Does Smarter Quantization Change the *Kind* of Mistakes LLMs Make?

Final project for **COE 549 – Advanced LLMs** (Lebanese American University, Fall 2026, Dr. Samer Saab Jr.) by **Abbass Aoun**.

Quantization barely changes a model's *accuracy*, yet many individual answers still change ("flips").
This project compares **GPTQ** with **round-to-nearest (RTN)** on the **same 4-bit grid** and asks not only
*how many* answers break, but *how* they break.

| | |
|---|---|
| **Target paper** | Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, ICLR 2023 |
| **Models** | Qwen2.5-Instruct **0.5B, 1.5B, 3B** |
| **Tasks** | GSM8K (math reasoning, 1,319 test questions) · TriviaQA (factual recall, no context, 9,960 unique validation questions) |
| **Methods compared** | FP16 · RTN-4bit · GPTQ-4bit (C4 calibration) · GPTQ-4bit (math calibration, 1.5B only); all 4-bit, group size 128, same grid |
| **Error judges** | Facts: Gemini 3.5 Flash Lite · Math: gpt-oss-120b (Groq) |
| **Compute** | Kaggle, free NVIDIA T4 GPUs |

## Research questions

- **RQ1:** How many answers flip after RTN vs GPTQ quantization? (McNemar test)
- **RQ2:** Do RTN and GPTQ produce different *error types* in the harmful flips? (χ² test; LLM judge checked against a second annotator with Cohen's κ)
- **RQ3:** Does the original model's confidence predict which answers flip? (AUROC)
- **Secondary 1:** Does calibrating GPTQ on math text help math, hurt facts, or change the error types?
- **Secondary 2:** Does the original model's confidence predict the *kind* of error?

**Harmful flip:** the FP16 model is right and the quantized model is wrong. **Repair flip:** the reverse.

## Main results

**Accuracy (%)**: FP16 / RTN / GPTQ

| Size | GSM8K | TriviaQA |
|---|---|---|
| 0.5B | 49.3 / 29.1 / 30.3 | 20.7 / 15.0 / 19.4 |
| 1.5B | 75.5 / 65.7 / 66.0 | 34.2 / 29.4 / 31.9 |
| 3B | 87.3 / 77.9 / 82.7 | 40.5 / 32.7 / 36.3 |

**RQ1: harmful flips, RTN vs GPTQ** (McNemar p on the questions only one method broke)

| Size | Math | Facts |
|---|---|---|
| 0.5B | 339 vs 322 (p = 0.29) | 875 vs 652 (p = 4e−19) |
| 1.5B | 198 vs 199 (p = 1.0) | 885 vs 752 (p = 2e−6) |
| 3B | 174 vs 113 (p = 2e−5) | 1,170 vs 817 (p = 3e−31) |

**RQ2: does the error mix differ between RTN and GPTQ?** (χ², p-value)

| Size | Math | Facts |
|---|---|---|
| 0.5B | 0.38 | 0.0055 |
| 1.5B | 0.29 | 0.35 |
| 3B | 0.15 | 0.74 |

**Math calibration (1.5B):** GSM8K 66.0% → **72.4%** (129 harmful flips instead of 199), but TriviaQA 31.9% → 28.3%.

**In one sentence:** GPTQ breaks fewer answers than RTN (always for facts, for math at 3B or with math calibration),
but the answers it breaks fail in mostly the same ways. Smarter quantization changes *how many* mistakes, not *what kind*.

Full numbers: [`results/`](results/).

## Repository layout

```
notebooks/
  00_pilot_fp16.ipynb           first small FP16 test (50 + 50 questions); kept for the record
  01_generate.ipynb             runs one model on all GSM8K + TriviaQA questions (set SIZE and TAG)
  02_quantize_model.ipynb       RTN and GPTQ for Qwen (set SIZE; CALIB = "c4" or "math")
  02b_gptq_check.ipynb          diagnostic: why plain GPTQ lost to RTN on Qwen; act-order + static groups
  03_flips.ipynb                accuracy, flips, McNemar, overlap, AUROC, lenient TriviaQA scoring
  04_judge.ipynb                LLM judge for error types, χ² test, Cohen's κ
  05_secondary_questions.ipynb  math calibration and confidence by error type
src/
  quantlib.py                   Quantizer, RTN, GPTQ (Algorithm 1: Cholesky, lazy blocks, damping,
                                act-order, static groups, true-sequential)
  helpers.py                    answer extraction and strict scoring for GSM8K and TriviaQA
results/
  qwen2.5-0.5b/  qwen2.5-1.5b/  qwen2.5-3b/   answers, flips, judge labels and statistics per size
  qwen2.5-1.5b-mathcal/                       GPTQ calibrated on GSM8K train (1.5B)
  summary/                                    outputs of notebook 05
demo/rtn-vs-gptq-simulator.html               interactive RTN vs GPTQ demo (open in any browser)
docs/                                         literature survey and presentation
```

The notebooks are **self-contained**: the code from `src/` is copied into them so they run on Kaggle without extra files.
`src/` holds the same code as readable modules. Lenient TriviaQA scoring is in notebook 03.

## How to run (Kaggle)

Run in this order. Each notebook takes the previous ones as Inputs (**+ Add Input → Your Work**).

1. **02_quantize_model** for each size (`SIZE` = `"0.5b"`, `"1.5b"` or `"3b"`): builds the RTN and GPTQ models and measures perplexity.
2. **01_generate** once per model: set `SIZE` and `TAG` (`"fp16"`, `"rtn4"`, `"gptq4"`, `"gptq4math"`).
3. **03_flips** per size: accuracy, flips and confidence.
4. **04_judge** per size: needs Kaggle Secrets `JUDGE_API_KEY` (Gemini) and `GROQ_API_KEY` (Groq). Free-tier limits may need a second day; attach the notebook itself as an Input to resume.
5. **05_secondary_questions**: takes all 03 and 04 notebooks as Inputs; no GPU.

Use **Save Version → Save & Run All (Commit)** so outputs are kept. Notebooks 01–02 need **GPU T4** and **Internet On**.

## Status

- [x] GPTQ paper reproduced on OPT-125M (within 0.1 perplexity of Table 3)
- [x] RTN and GPTQ built for 0.5B, 1.5B and 3B; GPTQ beats RTN on WikiText2 and C4 at every size
- [x] Answers for all models on all questions
- [x] Flip analysis, LLM judge and κ, secondary questions
- [ ] Final paper

## Notes

- Quantization is *simulated* (weights rounded to the 4-bit grid and stored in 16-bit). This gives the same answers as real INT4 kernels but says nothing about speed.
- Quantized model folders stay on Kaggle and are not in this repository.
- Judge agreement was checked against a **second LLM annotator (Claude)** on a sample of flips, not against human labels: κ = 0.50 (facts) and 0.45 (math, n = 30).
- AI tools were used to help write code and documents; all experiments were run and checked by the author.
