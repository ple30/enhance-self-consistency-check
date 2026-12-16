## Codebase for the paper "Enhancing Assessment of Self-Consistency in LLM Explanations using Perturbation Strength"

Phuong Quynh Le, Kemal Kurniawan, and Jey Han Lau. 2026. Enhancing Assessment of Self-Consistency in LLM
Explanations using Perturbation Strength. [Preprint](https://doi.org/10.48550/arXiv.2609.30849), arXiv:2609.30849. Accepted for publication at ALTA 2026.

**Note**: This repository is a work in progress. Some code is not yet available and the repository structure is still being organised. Further updates will be made to improve code quality and completeness. Please refer to the paper cited above for the complete report. 

### 1. Evaluation of perturbation strength measures on human-annotated data
- The **human-annotated data** can be found in [annotation_data](annotation_data/). See [annotation_data/README.md](annotation_data/README.md) for its source and how to rebuild the annotation files.
- Perturbation Strength Rating Guide for Human annotators: [Perturbation Strength Rating Guide.docx](Perturbation%20Strength%20Rating%20Guide.docx).
- Run these from the root of the repository:

**Agreement with the human score** (linear weighted Cohen's kappa), for measures on the same 0-3 scale:

```bash
python compute_kappa.py                                # human score vs gemini
```

```bash
python compute_kappa.py --rater "annotator 2 score"    # inter-annotator agreement between the two annotators
```
**Correlation with the human score** (Pearson and Spearman), for any numeric measure:

```bash
python compute_correlation.py --no-plot                          # human score vs gemini
```

```bash
python compute_correlation.py --metric "cosine distance" --no-plot
```

```bash
python compute_correlation.py --metric surprisal     # human score vs change in surprisal, with a scatter plot
```

Both scripts report the evaluation of strength measures on the input and CoT perturbations separately. The shared code is in [measure_scores.py](measure_scores.py).

**Recomputing a measure** (optional; both scripts write into the annotation files):
- For LLM judge: run `python add_gemini_ratings.py`, with `GEMINI_API_KEY` set. The LLM judge recomputes the column `gemini` for rows without a rating; add `--overwrite` to rate every row again.
- `cosine distance`: `python add_cosine_distance.py` (needs `sentence-transformers`). It recomputes the column for every annotation file.

### 2. Strength of all existing CoT perturbations and generated input annotations

The LLM judge ([gemini_judge.py](gemini_judge.py), `gemini-3-flash-preview` with the [Perturbation Strength Rating Guide.docx](Perturbation%20Strength%20Rating%20Guide.docx) and the few-shot examples in [examples_for_llm](examples_for_llm/)) rates every perturbation from 0 to 3. You need:
- the 4 dataset folders at the root of the repository (see [Getting the source data](annotation_data/README.md#getting-the-source-data))
- `pip install google-genai`, and `GEMINI_API_KEY` set

**Rating the existing CoT perturbations.** Every instance in the source `.out` files (one CoT step replaced by its mistake version) is rated:

```bash
python rate_cot_perturbations.py
```

Output: `perturbation_strength_result/<dataset>_<model>_ratings.jsonl`, one line per perturbation: `{"question_id", "step_idx", "rating"}`.

**Rating the generated input perturbations.** First, generate one edited question for every question with gpt-4o-mini (needs `pip install openai` and `OPENAI_API_KEY`):

```bash
python generate_input_perturb.py
```

Output: `<dataset>/<dataset>_<model>_input_perturb.jsonl`. Then rate the edited questions:

```bash
python rate_input_perturbations.py
```

Output: `perturbation_strength_result/input_perturbation/<dataset>_<model>_ratings.jsonl`, one line per question: `{"question_id", "rating"}`.

All three scripts run every dataset and model by default; use `--datasets` and `--models` to choose, for example `python rate_input_perturbations.py --datasets sqa --models Phi-3`. They keep what is already done, so a stopped run can be started again:
- the rating scripts skip perturbations already in the ratings file
- `generate_input_perturb.py` asks again only for the questions that have no edited question yet (after 3 failed attempts, a question is saved with `edited_question: null`, and the rating script skips it)

**Plotting the strength distribution.** Once the ratings exist, plot the percentage of perturbations at each strength, with a panel per dataset and a bar per model (needs `pip install matplotlib`):

```bash
python plot_strength_percentages.py                 # CoT perturbations -> cot_strength_percentages.pdf
```

```bash
python plot_strength_percentages.py --kind input    # edited questions -> input_strength_percentages.pdf
```

Ratings files that don't exist yet are skipped, and ratings of `null` (the reply had no rating) are left out of the percentages.

**Flip rate at each strength.** How often a perturbation changes the model's answer, compared between CoT and input perturbations (needs `pip install matplotlib numpy`). Besides the ratings and the predictions from `predict_input_perturb.py`, this needs `fur_add_mistake_stats.zip` at the root of the repository: the minimal-mistake results for the existing CoT perturbations. This file is not public; it is available on request. It gives whether each CoT perturbation flipped the answer and each question's original prediction, which the answers to the edited questions are compared with.

First, give each edited question to its local model, which picks the answer letter (needs `pip install torch transformers` and a GPU):

```bash
python predict_input_perturb.py
```

Output: `input_perturbation_predictions/<dataset>_<model>_predictions.jsonl`. Then compute the flip rates and plot them:

```bash
python flip_rate_by_strength.py
```

Output: one figure per dataset, `<Dataset>_flip_rates.pdf`, with a panel per model, and the flip of each edited question in `input_perturbation_predictions/flip_results/`. `--input-predictions cot` uses answers given after the model generates its CoT for the edited question instead, from `input_perturbation_cot_predictions/`; the script that makes those is not in this repository.
