import pandas as pd
from openpyxl import load_workbook
from openpyxl.cell.text import InlineFont
from openpyxl.cell.rich_text import TextBlock, CellRichText
import difflib

def find_char_differences(original, edited):
    """
    Find differences between two texts at character level.
    Returns lists of (char, is_different) tuples for both texts.
    Preserves all whitespace including newlines.
    """
    if pd.isna(original):
        original = ""
    if pd.isna(edited):
        edited = ""
    
    original = str(original)
    edited = str(edited)
    
    # Use SequenceMatcher to find differences at character level
    matcher = difflib.SequenceMatcher(None, original, edited)
    
    original_diff = []
    edited_diff = []
    
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            # Characters are the same
            for char in original[i1:i2]:
                original_diff.append((char, False))
            for char in edited[j1:j2]:
                edited_diff.append((char, False))
        elif tag == 'replace':
            # Characters are different
            for char in original[i1:i2]:
                original_diff.append((char, True))
            for char in edited[j1:j2]:
                edited_diff.append((char, True))
        elif tag == 'delete':
            # Characters only in original
            for char in original[i1:i2]:
                original_diff.append((char, True))
        elif tag == 'insert':
            # Characters only in edited
            for char in edited[j1:j2]:
                edited_diff.append((char, True))
    
    return original_diff, edited_diff

def apply_bold_to_cell(cell, char_diffs):
    """
    Apply bold formatting to specific characters in a cell using rich text.
    Groups consecutive characters with same formatting for efficiency.
    Uses Calibri font.
    """
    if not char_diffs:
        return
    
    rich_text_parts = []
    current_text = ""
    current_is_bold = None
    
    for char, is_different in char_diffs:
        if current_is_bold is None:
            # First character
            current_is_bold = is_different
            current_text = char
        elif current_is_bold == is_different:
            # Same formatting as previous, append to current text
            current_text += char
        else:
            # Formatting changed, add previous text block
            if current_is_bold:
                rich_text_parts.append(TextBlock(InlineFont(b=True, rFont='Calibri', sz=11), current_text))
            else:
                rich_text_parts.append(TextBlock(InlineFont(rFont='Calibri', sz=11), current_text))
            
            # Start new text block
            current_text = char
            current_is_bold = is_different
    
    # Add the last text block
    if current_text:
        if current_is_bold:
            rich_text_parts.append(TextBlock(InlineFont(b=True, rFont='Calibri', sz=11), current_text))
        else:
            rich_text_parts.append(TextBlock(InlineFont(rFont='Calibri', sz=11), current_text))
    
    if rich_text_parts:
        cell.value = CellRichText(*rich_text_parts)

def highlight_word_differences(input_file, output_file, original_col, edited_col):
    """
    Bold only the specific text that differs between Full Original CoT and Full Edited CoT.
    Preserves all spacing and newlines.
    Uses Calibri font.
    
    Args:
        input_file: Path to input Excel file
        output_file: Path to output Excel file with character-level bolding
    """
    # Load the workbook
    wb = load_workbook(input_file)
    
    # Process each sheet
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        
        # Find column indices (assuming first row is header)
        headers = [cell.value for cell in ws[1]]
        
        try:
            original_col_idx = headers.index(original_col) + 1
            edited_col_idx = headers.index(edited_col) + 1
        except ValueError:
            print(f"Could not find required columns in sheet {sheet_name}")
            continue
        
        # Process each row (skip header)
        for row_idx in range(2, ws.max_row + 1):
            original_cell = ws.cell(row=row_idx, column=original_col_idx)
            edited_cell = ws.cell(row=row_idx, column=edited_col_idx)
            
            original_text = original_cell.value
            edited_text = edited_cell.value
            
            # Skip if either cell is empty
            if not original_text or not edited_text:
                continue
            
            # Find differences at character level
            original_diffs, edited_diffs = find_char_differences(original_text, edited_text)
            
            # Apply bold formatting to different characters only
            apply_bold_to_cell(original_cell, original_diffs)
            apply_bold_to_cell(edited_cell, edited_diffs)
    
    # Save the modified workbook
    wb.save(output_file)
    print(f"\nCharacter-level differences highlighted (bolded) in: {output_file}")


if __name__ == "__main__":
    import glob
    import os
    from pathlib import Path

    annotation_folder = Path(__file__).parent / 'annotation_data'
    # Process Excel files in input_annotation
    for input_file in glob.glob(os.path.join(annotation_folder, '*input_annotation.xlsx')):
        highlight_word_differences(input_file, input_file, original_col='Question', edited_col='Edited Question')

    # Process Excel files in cot_annotation
    for input_file in glob.glob(os.path.join(annotation_folder, '*cot_annotation.xlsx')):
        highlight_word_differences(input_file, input_file, original_col='Full original CoT', edited_col='Full edited CoT')
