"""Build the annotation files in annotation_data/ by running every step in order.

Steps:
  sample      get_files.py          sample the questions for each model
  cot         sample_cot.py         <dataset>_cot_annotation.xlsx (perturbed CoTs)
  input       generate_input.py     <dataset>_input_annotation.xlsx (edited questions, OpenAI batch)
  highlight   highlight_changes.py  bold the differences in both files

Steps reuse what they already built (sampled ids, annotation files, batch results),
so the pipeline can be re-run or resumed.

Usage:
  python create_annotation_files.py                  # all steps
  python create_annotation_files.py --from input     # start at a step
  python create_annotation_files.py --only highlight # run one step
"""
import argparse

import generate_input
import get_files
import highlight_changes
import sample_cot

STEPS = {
    'sample': get_files.main,
    'cot': sample_cot.main,
    'input': generate_input.main,
    'highlight': highlight_changes.main,
}


def main():
    parser = argparse.ArgumentParser(description="Build the annotation files in annotation_data/.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--from', dest='start', choices=STEPS, help="start at this step")
    group.add_argument('--only', choices=STEPS, help="run only this step")
    args = parser.parse_args()

    names = list(STEPS)
    if args.only:
        names = [args.only]
    elif args.start:
        names = names[names.index(args.start):]

    for name in names:
        print(f"\n=== {name} ===")
        STEPS[name]()


if __name__ == "__main__":
    main()
