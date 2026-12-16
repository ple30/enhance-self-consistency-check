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
