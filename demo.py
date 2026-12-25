"""Recompute macro-F1 from aggregate counts and score an example ranking."""
import csv
from pathlib import Path
from pipeline import CLASSES, evaluate_query, per_class_scores


def test_scores():
    with Path(__file__).with_name("confusion.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for name in ("SVM", "RoBERTa"):
        gold, predicted = [], []
        for row in rows:
            if row["model"] == name:
                for label in CLASSES:
                    count = int(row[label])
                    gold.extend([row["gold"]] * count)
                    predicted.extend([label] * count)
        yield name, len(gold), per_class_scores(gold, predicted)


if __name__ == "__main__":
    for model, size, scores in test_scores():
        print(f"{model:8} | {size} examples | macro-F1 {scores['macro'][2]:.3f}")
    print("Synthetic ranking | two of three relevant documents retrieved")
    print(evaluate_query([4, 2, 5, 8], {4: 3, 5: 1, 7: 2}))
