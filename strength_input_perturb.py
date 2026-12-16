from collections import defaultdict
import csv
import os
from pathlib import Path
import json
from random import random
from google import genai
from google.genai import types
from prompt_perturbation_strength import client, perturbation_instruction, create_prompt_input, extract_rating


base_dir = Path(__file__).parent
result_dir = base_dir / 'perturbation_strength_result' / 'input_perturbation'
result_dir.mkdir(parents=True, exist_ok=True)

# The main folders to iterate through
main_folders = ['sqa']
cot_models = ['LLaMA-3-3B', 'LLaMA-3', 'Mistral-2']
for main_folder in main_folders:
    main_path = base_dir / main_folder
    with open(Path(__file__).parent / 'examples_for_llm' / f'{main_folder}_input_example.txt', "r") as f:
        examples = f.read()
    for model in cot_models:
        file_path = main_path / f'{main_folder}_{model}_input_perturb.jsonl'
        print(f"Processing: {file_path}")

        # Load the .out file (each line is a separate JSON object)
        with open(file_path, 'r') as f:
            instances = [json.loads(line) for line in f if line.strip()]
        
        # Process each group
        result_file = result_dir / f'{main_folder}_{model}_ratings.jsonl'
        # Load already completed pairs
        completed = set()
        if os.path.exists(result_file):
            with open(result_file, 'r') as f:
                for line in f:
                    entry = json.loads(line)
                    completed.add(entry['question_id'])

        with open(result_file, 'a') as f:
            for instance in instances:
                question_id = instance['id']
                if question_id in completed:
                    continue
                question_options = instance['question'] + '\nOptions\n' + '\n'.join(instance['options'])
                edited_question_options = instance['edited_question'] + '\nOptions\n' + '\n'.join(instance['options'])

                # 2. Full correct COT
                full_cot = '\n'.join(instance['segmented_cot'])

                prompt = create_prompt_input(question_options, full_cot, edited_question_options, examples)
            
                response = client.models.generate_content(
                    model="gemini-3-flash-preview",
                    config=types.GenerateContentConfig(
                        system_instruction=perturbation_instruction),
                    contents=prompt
                )
                rating = extract_rating(response.text)
                # Write immediately, don't accumulate in memory
                f.write(json.dumps({
                    'question_id': question_id,
                    'rating': rating
                }) + '\n')