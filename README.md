## Codebase for the paper "Enhancing Assessment of Self-Consistency in LLM Explanations using Perturbation Strength"

Phuong Quynh Le, Kemal Kurniawan, and Jey Han Lau. 2026. Enhancing Assessment of Self-Consistency in LLM
Explanations using Perturbation Strength. [Preprint](https://doi.org/10.48550/arXiv.2609.30849), arXiv:2609.30849. Accepted for publication at ALTA 2026.

**Note**: This repository is a work in progress. Some code is not yet available and the repository structure is still being organised. Further updates will be made to improve code quality and completeness. Please refer to the paper cited above for the complete report. 

### Evaluation of perturbation strength measures on human-annotated data
- The human-annotated data can be found in [annotation_data](annotation_data/). See [annotation_data/README.md](annotation_data/README.md) for its source and how to rebuild the annotation files.
- Perturbation Strength Rating Guide for Human annotators: [Perturbation Strength Rating Guide.docx](Perturbation%20Strength%20Rating%20Guide.docx).

#### How to evaluate the strength measures

The annotation files already hold the human scores and the score of each measure (see the columns in [annotation_data/README.md](annotation_data/README.md#human-annotated-data)). Run these from the root of the repository:

```bash
pip install pandas openpyxl scikit-learn scipy matplotlib
```

**Agreement with the human score** (linear weighted Cohen's kappa), for measures on the same 0-3 scale:

```bash
python compute_kappa.py                                # human score vs gemini
```

```bash
python compute_kappa.py --rater "annotator 2 score"    # agreement between the two annotators (CoT files only)
```

**Correlation with the human score** (Pearson and Spearman), for any numeric measure:

```bash
python compute_correlation.py                          # human score vs gemini, with a scatter plot
```

```bash
python compute_correlation.py --metric "cosine distance" --no-plot
```

```bash
python compute_correlation.py --metric surprisal --no-plot
```

Each script reports the input and CoT perturbations separately (`--kinds input` or `--kinds cot` for one), on all rows and on the rows with a human score of 0 or 3 and of 1 or 2. Only rows with a human score from 0 to 3 are used. The shared code is in [evaluate_strength_measures.py](evaluate_strength_measures.py).

**Recomputing a measure** (optional; both scripts write into the annotation files):
- `gemini`: `python rate_annotation_files.py`, with `GEMINI_API_KEY` set. Only rows without a rating are rated; add `--overwrite` to rate every row again.
- `cosine distance`: `python cosine_distance.py` (needs `sentence-transformers`). It recomputes the column for every annotation file.

