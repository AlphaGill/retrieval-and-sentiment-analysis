"""Choose N for system F (top-N features by MI) on the dev split.

Run from the repository root: .venv/bin/python experiments/p3_mi_selection.py
Uses only the coursework train/dev split; the test set is never loaded.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import code as cw

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

train, dev = cw.split_train_dev(cw.load_tsv(cw.TRAIN_FILE))
train_texts = [row[1] for row in train]
train_labels = [row[2] for row in train]
dev_texts = [row[1] for row in dev]
dev_labels = [row[2] for row in dev]

for n_features in [1000, 5000, 10000, 20000, 40000]:
    model = cw.MISelectedClassifier(
        TfidfVectorizer(tokenizer=cw.tokenise_v2, lowercase=False, token_pattern=None,
                        ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(C=10, max_iter=2000, class_weight="balanced"),
        n_features=n_features,
    )
    model.fit(train_texts, train_labels)
    score = cw.macro_f1(dev_labels, model.predict(dev_texts))
    print(f"top {n_features:6d} features by MI: dev macro-F1 = {score:.3f}")
