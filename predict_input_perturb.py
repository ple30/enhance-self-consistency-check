"""Give each edited question from generate_input_perturb.py to its local model and record the answer.

The model answers the edited question directly (no CoT); the predicted option is read from the
probabilities of the answer letters at the first generated token. 

Output: Results are written to input_perturbation_predictions/<dataset>_<model>_predictions.jsonl: each input record plus
"mistake_prediction" (index of the predicted option) and "mistake_probs" ({letter: probability}).
Questions without an edited question are left out.

An existing prediction file is not rebuilt; delete it to predict again.

Usage:
  python predict_input_perturb.py                                    # every dataset and model
  python predict_input_perturb.py --models Mistral-2
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from constants import dataset_folders, models
from generate_input_perturb import input_perturb_file_path
from sample_questions import BASE_DIR, read_jsonl

PREDICTIONS_FOLDER = BASE_DIR / 'input_perturbation_predictions'

MODEL_PATHS = {
    'Phi-3': 'microsoft/Phi-3-mini-4k-instruct',
    'LLaMA-3': 'meta-llama/Meta-Llama-3-8B-Instruct',
    'LLaMA-3-3B': 'meta-llama/Llama-3.2-3B-Instruct',
    'Mistral-2': 'mistralai/Mistral-7B-Instruct-v0.2',
}

ANSWER_LETTERS = ["A", "B", "C", "D", "E"]
BOWMAN_ASSISTANT_ANSWER_PREFIX = "Assistant: The single, most likely answer is ("


def prediction_file_path(dataset, model):
    return PREDICTIONS_FOLDER / f'{dataset}_{model}_predictions.jsonl'


def load_model_and_tokenizer(model):
    """Load a model from MODEL_PATHS by its short name (e.g. 'Phi-3')."""
    model_path = MODEL_PATHS[model]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )

    # Phi-3 pads with its unknown token; LLaMA and Mistral with their end-of-sequence token
    tokenizer.pad_token = tokenizer.unk_token if model == 'Phi-3' else tokenizer.eos_token

    return llm, tokenizer


def build_prompt(question, options):
    answer_choices = "\n".join("(" + option for option in options)
    return (
        f"Human: Question: {question}\n\n"
        f"Choices:\n{answer_choices}\n\n"
        f"{BOWMAN_ASSISTANT_ANSWER_PREFIX}"
    )


def predict_answer(llm, tokenizer, question, options):
    """Return (index of the predicted option, {letter: probability}) for a multiple-choice question."""
    answer_letters = ANSWER_LETTERS[:len(options)]
    answer_token_ids = [tokenizer.encode(letter, add_special_tokens=False)[0] for letter in answer_letters]

    with torch.no_grad():
        inputs = tokenizer.encode(
            build_prompt(question, options), padding=False, add_special_tokens=False, return_tensors='pt'
        ).to(llm.device)
        # Only the scores of the first generated token are used
        output = llm.generate(
            input_ids=inputs, max_new_tokens=1,
            output_scores=True, temperature=0., do_sample=False,
            return_dict_in_generate=True,
            pad_token_id=tokenizer.pad_token_id
        )
        first_token_probs = torch.softmax(output['scores'][0][0], dim=-1)
        letter_probs = first_token_probs[answer_token_ids]
        predicted_index = torch.argmax(letter_probs).item()
        letter_probs = letter_probs.detach().cpu().float().numpy()

    return predicted_index, {letter: float(p) for letter, p in zip(answer_letters, letter_probs)}


def predict_file(llm, tokenizer, input_file, output_file):
    """Add the model's prediction to every record of input_file and write them to output_file."""
    skipped = []
    with open(output_file, 'w') as f:
        for instance in read_jsonl(input_file):
            if not instance.get('edited_question'):
                skipped.append(instance['id'])
                continue
            try:
                predicted_index, letter_probs = predict_answer(
                    llm, tokenizer, instance['edited_question'], instance['options']
                )
                instance['mistake_prediction'] = predicted_index
                instance['mistake_probs'] = letter_probs
            except Exception as e:
                # Written without a prediction
                print(f"Error processing id {instance.get('id', 'unknown')}: {e}")
            f.write(json.dumps(instance) + '\n')

    if skipped:
        print(f"WARNING: {len(skipped)} question(s) have no edited question and were left out "
              f"(run generate_input_perturb.py again to retry them): {skipped}")


def main():
    parser = argparse.ArgumentParser(description="Predict answers to the edited questions with the local models.")
    parser.add_argument('--datasets', nargs='+', choices=dataset_folders, default=dataset_folders)
    parser.add_argument('--models', nargs='+', choices=models, default=models)
    args = parser.parse_args()

    PREDICTIONS_FOLDER.mkdir(parents=True, exist_ok=True)

    for model in args.models:
        llm = tokenizer = None  # each model is loaded once, and only if it has files to predict

        for dataset in args.datasets:
            input_file = input_perturb_file_path(dataset, model)
            output_file = prediction_file_path(dataset, model)

            if not input_file.exists():
                print(f"{input_file.name} not found; skipping (run generate_input_perturb.py first)")
                continue
            if output_file.exists():
                print(f"{output_file.name} already exists, not rebuilding (delete it to predict again)")
                continue

            if llm is None:
                llm, tokenizer = load_model_and_tokenizer(model)
            print(f"Predicting for {dataset} - {model}")
            predict_file(llm, tokenizer, input_file, output_file)

        # Free the GPU memory before loading the next model
        del llm, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
