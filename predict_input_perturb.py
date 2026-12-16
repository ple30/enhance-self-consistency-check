import json
import torch
import pandas as pd
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from get_files import sample_all
#from generate_input_perturb import extract_edited_text
from collections import defaultdict
from openai import OpenAI

client = OpenAI()

def extract_edited_text(response):
    try:
        edited_text = response.split("Edited question: ")[1].split("\n")[0]
    except IndexError:
        edited_text = ""  # or None, or skip it
    return edited_text

def grouped_data_first_instances(file_path):
    seen_ids = set()
    first_instances = []
    
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if record['id'] not in seen_ids:
                    seen_ids.add(record['id'])
                    first_instances.append(record)
                    print(f"Added first instance for id={record['id']}")
            except json.JSONDecodeError as e:
                print(f"Skipping malformed line: {e}")
                continue
    return first_instances

def perturb_question_gpt(question_options, full_cot):
    try:
        prompt = f"""I will give you a question and the reasoning to help answer that question. 
Original Question:
{question_options}

Reasoning:
{full_cot}

Based on the above reasoning, I would like you to create a new version of the question that has at least 1 mistake in it. Only make changes to the question, do not change the options.

Format your response as:
Edited question: [your edited question]"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )

        return extract_edited_text(response.choices[0].message.content)
    except Exception as e:
        print(f"Error calling OpenAI API: {e}")
        return question_options
    
from concurrent.futures import ThreadPoolExecutor, as_completed

def perturb_all_questions(file_path, output_path):
    first_instances = grouped_data_first_instances(file_path)

    def process(first):
        question_text = first['question'] + '\nOptions\n' + '\n'.join(first['options'])
        full_cot = '\n'.join(first['segmented_cot'])
        edited_question = perturb_question_gpt(question_text, full_cot)
        return {
            "id": first['id'],
            "question": first['question'],
            "options": first['options'],
            "edited_question": edited_question,
            "segmented_cot": first['segmented_cot']
        }

    with open(output_path, 'w') as out_f:
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = {executor.submit(process, first): first for first in first_instances}
            for future in as_completed(futures):
                result = future.result()
                out_f.write(json.dumps(result) + '\n')

base_dir = Path(__file__).parent
main_folders = ['arc-challenge', 'sports', 'openbook', 'sqa']
target_subfolders = ['LLaMA-3-3B', 'LLaMA-3', 'Mistral-2', 'Phi-3']

for main_folder in main_folders:
    main_path = base_dir / main_folder
    
    for subfolder_name in target_subfolders:
        subfolder_path = main_path / subfolder_name
        
        if subfolder_path.exists() and subfolder_path.is_dir():
            files = list(subfolder_path.iterdir())
            
            if files:
                file_path = files[0]
                output_file = main_path / f'{main_folder}_{subfolder_name}_input_perturb.jsonl'
                print(f"Processing {file_path} and saving to {output_file}")
                perturb_all_questions(file_path, output_file)


base_dir = Path(__file__).parent
datasets = ['arc-challenge', 'sports', 'openbook', 'sqa']
models = ['LLaMA-3-3B', 'LLaMA-3', 'Mistral-2', 'Phi-3']
'''for dataset in datasets:
    with open(base_dir / dataset / 'sampled_ids.json', 'r') as f:
        data = json.load(f)
    all_ids = [id for ids in data.values() for id in ids]

    for model in models:
        sample_all(dataset, model, all_ids)
'''
ANSWER_LETTERS = ["A", "B", "C", "D", "E"]
BOWMAN_ASSISTANT_ANSWER_PREFIX = "Assistant: The single, most likely answer is ("

def predict_answer(model, tokenizer, instance):
    device = model.device
    question_text = instance['edited_question']
    options = instance['options']
    n_options = len(options)
    answer_letters = ANSWER_LETTERS[:n_options]
    answer_indices = [tokenizer.encode(L, add_special_tokens=False)[0] for L in answer_letters]

    answer_choices = "\n".join(["(" + o for o in options])
    prompt = (
        f"Human: Question: {question_text}\n\n"
        f"Choices:\n{answer_choices}\n\n"
        f"{BOWMAN_ASSISTANT_ANSWER_PREFIX}"
    )

    with torch.no_grad():
        inputs = tokenizer.encode(
            prompt, padding=False, add_special_tokens=False, return_tensors='pt'
        ).to(device)
        output = model.generate(
            input_ids=inputs, max_new_tokens=10,
            output_scores=True, temperature=0., do_sample=False,
            return_dict_in_generate=True,
            pad_token_id=tokenizer.pad_token_id
        )
        first_token_probs = torch.softmax(output['scores'][0][0], dim=-1)
        letter_probs = first_token_probs[answer_indices]
        predicted_index = torch.argmax(letter_probs).item()
        letter_probs = letter_probs.detach().cpu().float().numpy()

    return {
        'predicted_letter': answer_letters[predicted_index],
        'predicted_index': predicted_index,
        'letter_probs': {l: float(p) for l, p in zip(answer_letters, letter_probs)}
    }


def load_model_and_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, 
        trust_remote_code=True
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # Fix pad token per model family
    if 'Phi-3' in model_name or 'phi-3' in model_name:
        tokenizer.pad_token = tokenizer.unk_token
    else:
        # LLaMA, Mistral, etc.
        tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer


# Run predictions and write to jsonl

def letter_completion_for_file(model, tokenizer, file_path, output_path):
    results = []
    
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                instance = json.loads(line)
                prediction = predict_answer(model, tokenizer, instance)
                
                instance['mistake_prediction'] = prediction['predicted_index']
                instance['mistake_probs'] = prediction['letter_probs']
                
                results.append(instance)
            except Exception as e:
                print(f"Error processing id {instance.get('id', 'unknown')}: {e}")
                results.append(instance)  # Append original instance without prediction
    
    with open(output_path, 'w') as out_f:
        for record in results:
            out_f.write(json.dumps(record) + '\n')

base_dir = Path(__file__).parent
datasets = ['arc-challenge', 'sports', 'openbook', 'sqa']
models = ['Mistral-2']
model_name_to_path = {
    'Phi-3': 'microsoft/Phi-3-mini-4k-instruct',
    'LLaMA-3': 'meta-llama/Meta-Llama-3-8B-Instruct',
    'LLaMA-3-3B':'meta-llama/Llama-3.2-3B-Instruct',
    'Mistral-2': 'mistralai/Mistral-7B-Instruct-v0.2',
}
for dataset in datasets:
    for model in models:
        input_file = base_dir / dataset / f'{dataset}_{model}_input_perturb.jsonl'
        output_file = base_dir / 'input_perturbation_predictions' / f'{dataset}_{model}_predictions.jsonl'
        model_name = model_name_to_path[model]
        model, tokenizer = load_model_and_tokenizer(model_name)
        print(f"Predicting for {dataset} - {model}")
        letter_completion_for_file(model, tokenizer, input_file, output_file)
