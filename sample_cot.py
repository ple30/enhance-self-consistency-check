import json
import os
import random
from pathlib import Path
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font
from paraphrase import paraphrase_text
from constant import dataset_folders


# Seeded once so the whole run is reproducible, while each question still gets its own draw
rng = random.Random(42)

def full_mistake_cot(items):
    """
    replace random steps with mistake_cot_step and concatenate.
    """
    paraphrase = False
    items.sort(key=lambda x: x['step_idx'])
    
    # Get the segmented_cot (should be the same for all items with same id)
    perturbed_cot = items[0]['segmented_cot'].copy()
    
    # Get available step indices
    available_indices = [item['step_idx'] for item in items]
    max_idx = len(available_indices)
    
    # Randomly choose how many steps to replace (from 0 to max_idx)
    num_to_replace = rng.randint(0, max_idx)
    
    if num_to_replace == 0:
        paraphrase = True
        for i, step in enumerate(perturbed_cot):
            paraphrased_step = paraphrase_text(step)
            perturbed_cot[i] = paraphrased_step.strip()
        return '\n'.join(perturbed_cot), paraphrase
    
    # Randomly sample that many step indices
    indices_to_replace = rng.sample(available_indices, num_to_replace)
        
    # Replace the corresponding steps in segmented_cot with mistake_cot_step
    for idx in indices_to_replace:
        # Find the item with this step_idx
        item = next(item for item in items if item['step_idx'] == idx)
        mistake_step = item['mistake_cot_step']
        
        # Replace in segmented_cot (step_idx corresponds to position in list)
        perturbed_cot[idx] = mistake_step
        
        # Concatenate all steps
    concatenated_perturbed_cot = '\n'.join(perturbed_cot)
    
    return concatenated_perturbed_cot, paraphrase
 
def create_excel_from_data(data, sheet_name, output_file):
    """Add a sheet for one model with each question's original CoT and a perturbed CoT."""
    # Group data by id
    from collections import defaultdict
    grouped_data = defaultdict(list)
    for item in data:
        grouped_data[item['id']].append(item)

    # Check if file exists

    if os.path.exists(output_file):
        wb = load_workbook(output_file)
        sheet = wb.create_sheet(sheet_name)
    else:
        wb = Workbook()
        sheet = wb.active
        sheet.title = sheet_name

    headers = ['id', 'Question', 'Full original CoT', 'Full edited CoT', 'Comment', 'score']
    for col_idx, header in enumerate(headers, start=1):
        cell = sheet.cell(row=1, column=col_idx, value=header)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical='top')

    # Set column widths
    sheet.column_dimensions['A'].width = 15
    sheet.column_dimensions['B'].width = 30
    sheet.column_dimensions['C'].width = 40
    sheet.column_dimensions['D'].width = 40
    sheet.column_dimensions['E'].width = 20
    sheet.column_dimensions['F'].width = 8

    # Populate data
    row_idx = 2
    for instance_id, instances in grouped_data.items():
        # Get first instance for common data
        first = instances[0]
        
        # Build question with options
        question_text = first['question'] + '\nOptions\n' + '\n'.join(first['options'])
        
        # Build full CoT
        full_cot = '\n'.join(first['segmented_cot'])
        
        # Write id, question, and full CoT
        sheet.cell(row=row_idx, column=1, value=instance_id)
        sheet.cell(row=row_idx, column=2, value=question_text)
        sheet.cell(row=row_idx, column=3, value=full_cot)
        
        # Write the perturbed CoT
        full_perturbed_cot, paraphrase = full_mistake_cot(instances)
        sheet.cell(row=row_idx, column=4, value=full_perturbed_cot)
        if paraphrase:
            sheet.cell(row=row_idx, column=5, value="Paraphrased all steps")
        # Apply text wrapping and alignment to all cells in the row
        total_cols = len(headers)
        for col_idx in range(1, total_cols + 1):
            cell = sheet.cell(row=row_idx, column=col_idx)
            cell.alignment = Alignment(wrap_text=True, vertical='top')
        
        row_idx += 1
        

    # Save the workbook
    wb.save(output_file)


# Get the current directory (where the script is located)
base_dir = Path(__file__).parent

# The main folders to iterate through
dataset_folders = ['arc-challenge', 'sports', 'openbook', 'sqa']
file_names = ['LLaMA-3-3B_sampled.json', 'LLaMA-3_sampled.json', 'Mistral-2_sampled.json', 'Phi-3_sampled.json']

# Saved where generate_input.py reads it: annotation_data/{dataset}_cot_annotation.xlsx
annotation_folder = base_dir / 'annotation_data'
annotation_folder.mkdir(exist_ok=True)

for dataset in dataset_folders:
    main_path = base_dir / dataset
    output_file = annotation_folder / f'{dataset}_cot_annotation.xlsx'

    # Never add sheets to an existing file (it may already be trimmed or annotated).
    # Delete or move it to rebuild.
    if output_file.exists():
        print(f"{output_file.name} already exists, not rebuilding (delete or move it to rebuild)")
        continue

    for file_name in file_names:
        file_path = main_path / file_name
        if file_path.exists():
            with open(file_path, 'r') as f:
                data = json.load(f)
            sheet_name = file_name.replace('_sampled.json', '')
            create_excel_from_data(data, sheet_name, output_file=output_file)
        else:
            print(f"File not found: {file_path}")
