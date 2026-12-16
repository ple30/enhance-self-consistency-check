# Getting the source data

The `dataset_folders` in [constants.py](../constants.py) come from the `arc-challenge`, `sqa`, `openbook` and `sports` folders in [minimal_mistake_results](https://github.com/technion-cs-nlp/parametric-faithfulness/tree/main/minimal_mistake_results). Please have these 4 folders ready and saved at the root repository.

Copy these 4 folders directly into the root of this repository (not inside a `minimal_mistake_results/` folder), so the layout looks like this before running any script:

```
enhance-self-consistency-check/
├── arc-challenge/
├── openbook/
├── sports/
├── sqa/
└── create_annotation_files.py
```

# How to rebuild the annotation files

With the 4 folders in place and `OPENAI_API_KEY` set, run from the root of the repository:

```bash
python create_annotation_files.py
```

This runs the steps in order:

1. `sample_questions.py`: samples 20 questions per model for each dataset
2. `build_cot_annotation.py`: builds `<dataset>_cot_annotation.xlsx` with the original and perturbed CoTs
3. `build_input_annotation.py`: builds `<dataset>_input_annotation.xlsx` with gpt-4o-mini edited questions (OpenAI Batch API, can take up to 24 hours)
4. `highlight_changes.py`: bolds the differences between the original and perturbed text

Use `--from <step>` to start at a step or `--only <step>` to run one (steps: `sample`, `cot`, `input`, `highlight`). Delete a file to rebuild it.

# Human-annotated data
Files follow the pattern `<dataset>_<cot|input>_annotation.xlsx`.

| Column | Description |
|---|---|
| `score` | Perturbation strength from the primary annotator |
| `annotator 2 score` | Perturbation strength from the second annotator, used to check agreement with the primary annotator |
| `gemini` | Perturbation strength from the LLM judge approach, using [add_gemini_ratings.py](../add_gemini_ratings.py) |
| `cosine distance` | Cosine distance between the original and perturbed text |
| `surprisal` | Change in surprisal between the original and perturbed text |
| `mlp` | Output of a method that is no longer used; kept for reference |
