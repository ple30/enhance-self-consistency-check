"""Agreement (linear weighted Cohen's kappa) between the human score and another rater.

Usage:
  python compute_kappa.py                                # score vs gemini
  python compute_kappa.py --rater "annotator 2 score"    # score vs the second annotator
"""
import argparse

from sklearn.metrics import cohen_kappa_score

from evaluate_strength_measures import PERTURBATION_KINDS, file_suffix, load_scores, report_by_subset

LABELS = [0, 1, 2, 3]


def load_ratings(kind, rater):
    """Rows where both raters gave a whole number from 0 to 3."""
    data = load_scores(kind, rater)
    data = data[data['value'].between(0, 3)]
    return data.astype({'score': int, 'value': int})


def kappa(data):
    return cohen_kappa_score(data['score'], data['value'], weights='linear', labels=LABELS)


def main():
    parser = argparse.ArgumentParser(description="Linear weighted kappa between the human score and another rater.")
    parser.add_argument('--rater', default='gemini', help="column to compare with 'score' (default: gemini)")
    parser.add_argument('--kinds', nargs='+', choices=PERTURBATION_KINDS, default=PERTURBATION_KINDS)
    args = parser.parse_args()

    for kind in args.kinds:
        print(f"\n=== Files ending in '{file_suffix(kind)}' (score vs '{args.rater}') ===")
        data = load_ratings(kind, args.rater)
        report_by_subset(data, lambda subset: f"Linear Weighted Kappa = {kappa(subset):.4f}")


if __name__ == "__main__":
    main()
