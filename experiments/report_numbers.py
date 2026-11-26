"""Recompute every number quoted in the report that is not printed directly in a table.

Run from the repository root after code.py:  .venv/bin/python experiments/report_numbers.py
Reads the data files and the outputs written by code.py; the test set is only read for
counts and overlap checks (nothing is chosen from it).
"""

import csv
import os
import re
import statistics
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import code as cw  # noqa: E402

OUT = "outputs"


def pct(a, b):
    return 100.0 * a / b


# ---------------------------------------------------------------- IR evaluation
print("== IR evaluation")
scores = {}
with open("ir_eval.csv") as f:
    for row in csv.DictReader(f):
        if row["query_number"] != "mean":
            scores[(int(row["system_number"]), int(row["query_number"]))] = row
metrics = ["P@10", "R@50", "r-precision", "AP", "nDCG@10", "nDCG@20"]
with open(os.path.join(OUT, "ir_significance.csv")) as f:
    sig = list(csv.DictReader(f))
for row in sig:
    m = row[list(row)[0]]
    best, second = None, None
    for key in row:
        if "best" in key.lower() and "second" not in key.lower() and "2nd" not in key.lower():
            best = row[key]
        if "second" in key.lower() or "2nd" in key.lower():
            second = row[key]
    print("  significance row:", dict(row))
for m in metrics:
    means = {}
    for s in range(1, 7):
        means[s] = statistics.mean(float(scores[(s, q)][m]) for q in range(1, 11))
    ranked = sorted(means, key=lambda s: -means[s])
    b, r = ranked[0], ranked[1]
    diffs = [float(scores[(b, q)][m]) - float(scores[(r, q)][m]) for q in range(1, 11)]
    wins = sum(d > 1e-9 for d in diffs)
    losses = sum(d < -1e-9 for d in diffs)
    ties = 10 - wins - losses
    print(f"  {m}: best S{b} {means[b]:.3f}, second S{r} {means[r]:.3f}, gap {means[b]-means[r]:.3f}; "
          f"best wins {wins}, loses {losses}, ties {ties}; max diff {max(diffs):+.3f}, "
          f"min diff {min(diffs):+.3f}; s.d. of diffs {statistics.stdev(diffs):.3f}")
    if m == "AP":
        q5 = (float(scores[(r, 5)][m]), float(scores[(b, 5)][m]))
        rest = [d for q, d in zip(range(1, 11), diffs) if q != 5]
        print(f"    q5: S{r}={q5[0]:.3f}, S{b}={q5[1]:.3f}; share of total gap from q5 = "
              f"{diffs[4] / sum(diffs):.2f}; other nine: S{r} wins {sum(d < 0 for d in rest)}, "
              f"mean gap without q5 {statistics.mean(rest):.3f}")

# ---------------------------------------------------------------- Token analysis
print("== Token analysis")
names, texts = cw.load_corpora()
stopwords = cw.load_stopwords()
docs = [cw.preprocess(t, stopwords) for t in texts]
counts = Counter(names)
print("  verses:", dict(counts), "total", len(names), f"OT share {pct(counts['OT'], len(names)):.1f}%")
print("  stopwords in list:", len(stopwords))
all_types = set(t for d in docs for t in d)
df = Counter(t for d in docs for t in set(d))
kept = [t for t in all_types if df[t] >= cw.MIN_DOCS]
print(f"  token types {len(all_types)}, removed by <{cw.MIN_DOCS}-verse threshold "
      f"{len(all_types) - len(kept)}, kept {len(kept)}")
for target in sorted(counts):
    rows_all = cw.token_scores(docs, names, target, min_docs=1)
    rows_cut = cw.token_scores(docs, names, target)
    for method in ["mi", "chi2"]:
        top_all = [r["token"] for r in sorted(sorted(rows_all, key=lambda r: r["token"]),
                                               key=lambda r: -r[method])[:10]]
        top_cut = [r["token"] for r in sorted(sorted(rows_cut, key=lambda r: r["token"]),
                                               key=lambda r: -r[method])[:10]]
        print(f"  {target} {method}: top-10 unchanged by threshold: {top_all == top_cut}")
    mi10 = [r["token"] for r in sorted(rows_cut, key=lambda r: -r["mi"])[:10]]
    chi10 = [r["token"] for r in sorted(rows_cut, key=lambda r: -r["chi2"])[:10]]
    print(f"  {target}: MI and chi2 top-10 share {len(set(mi10) & set(chi10))} tokens; "
          f"MI only {sorted(set(mi10) - set(chi10))}; chi2 only {sorted(set(chi10) - set(mi10))}")
    down = []
    for r in rows_cut:
        if r["token"] in set(mi10) | set(chi10) and r["rate_target"] < r["rate_other"]:
            down.append(f"{r['token']}({r['n11']} verses, {100*r['rate_target']:.1f}% vs {100*r['rate_other']:.1f}%)")
    print(f"  {target}: top-10 tokens less common in target: {down}")

ot = [t for n, t in zip(names, texts) if n == "OT"]
quran = [t for n, t in zip(names, texts) if n == "Quran"]
bible = [t for n, t in zip(names, texts) if n != "Quran"]
print("  OT verses with 'LORD':", sum(bool(re.search(r"\bLORD\b", t)) for t in ot))
q_muh = [t for t, d in zip(texts, docs) if "muhammad" in d]
q_muh_quran = [t for n, t, d in zip(names, texts, docs) if n == "Quran" and "muhammad" in d]
print("  Quran verses with token muhammad:", len(q_muh_quran), "of which with '(Muhammad)':",
      sum("(Muhammad)" in t for t in q_muh_quran), "; all verses with muhammad:", len(q_muh))
print(f"  verses with a parenthetical gloss: Quran {pct(sum('(' in t for t in quran), len(quran)):.1f}%, "
      f"Bible {pct(sum('(' in t for t in bible), len(bible)):.2f}%")
print("  occurrences of 'Allah' in the Quran:", sum(len(re.findall(r"\bAllah\b", t)) for t in quran))
for c in sorted(counts):
    lengths = [len(t.split()) for n, t in zip(names, texts) if n == c]
    print(f"  mean verse length {c}: {statistics.mean(lengths):.1f} words")

# ---------------------------------------------------------------- Topic analysis
print("== Topic analysis")
with open(os.path.join(OUT, "part2_lda_corpus_topic_averages.csv")) as f:
    avg = list(csv.DictReader(f))
corpora = ["NT", "OT", "Quran"]
for c in corpora:
    total = sum(float(r[c]) for r in avg)
    print(f"  {c}: averages sum to {total:.3f}")
quran_mass = sum(float(r["Quran"]) for r in avg if r["topic"] in {"7", "10", "4", "13"})
print(f"  Quran mass in T7+T10+T4+T13: {quran_mass:.3f}")
print("  topics where each corpus has the highest average:",
      {c: sum(max(corpora, key=lambda x: float(r[x])) == c for r in avg) for c in corpora})
for k in ["0", "3", "4", "7", "8", "16"]:
    r = [x for x in avg if x["topic"] == k][0]
    print(f"  T{k}: NT {float(r['NT']):.3f} OT {float(r['OT']):.3f} Quran {float(r['Quran']):.3f} | {r['top_words']}")

# ---------------------------------------------------------------- Classification
print("== Classification")
all_rows = cw.load_tsv(cw.TRAIN_FILE)
test = cw.load_tsv(cw.TEST_FILE)
train, dev = cw.split_train_dev(all_rows)
dist = Counter(r[2] for r in all_rows)
print("  label shares (8,000):", {k: f"{pct(v, len(all_rows)):.1f}%" for k, v in dist.items()})
print("  dev negatives:", sum(r[2] == "negative" for r in dev), "test negatives:", sum(r[2] == "negative" for r in test))
print("  train/test overlap: ids", len({r[0] for r in all_rows} & {r[0] for r in test}),
      "texts", len({r[1].strip().lower() for r in all_rows} & {r[1].strip().lower() for r in test}))

train_tokens = [cw.baseline_tokenise(r[1]) for r in train]
lower_types = set(w for r in train for w in r[1].lower().split())
model = cw.BaselineSVM().fit([r[1] for r in train], [r[2] for r in train])
X = cw.bow_matrix(train_tokens, model.word2id)
print(f"  vocabulary: {len(lower_types)} lower-cased whitespace types -> {len(model.word2id) - 1} after "
      f"punctuation removal; matrix {X.shape[0]} x {X.shape[1]} = {X.shape[0] * X.shape[1]:,} cells, "
      f"{X.nnz} non-zero ({pct(X.nnz, X.shape[0] * X.shape[1]):.2f}%, {X.nnz / X.shape[0]:.1f} per sentence)")
by_class = {c: [t for t, r in zip(train_tokens, train) if r[2] == c] for c in cw.CLASSES}
print("  training sentences containing 'not' (baseline tokens):",
      {c: sum("not" in t for t in by_class[c]) for c in cw.CLASSES})
print("  training sentences containing 'good':", {c: sum("good" in t for t in by_class[c]) for c in cw.CLASSES})
svm = model.model
classes = list(svm.classes_)
pair = 0
for i in range(len(classes)):
    for j in range(i + 1, len(classes)):
        if {classes[i], classes[j]} == {"negative", "positive"}:
            w = svm.coef_[pair].toarray().ravel() if hasattr(svm.coef_, "toarray") else svm.coef_[pair]
            sign = 1 if classes[i] == "negative" else -1   # positive weight -> first class of the pair
            for word in ["good", "really"]:
                print(f"  neg-vs-pos weight of '{word}' (towards negative > 0): {sign * w[model.word2id[word]]:+.3f}")
        pair += 1

systems = cw.classical_systems()
texts_tr, labels_tr = [r[1] for r in train], [r[2] for r in train]
for key in systems:
    if key.startswith("C:") or key.startswith("D:"):
        m = systems[key].fit(texts_tr, labels_tr)
        pred = m.predict([r[1] for r in dev])
        print(f"  {key[:2]} dev negatives predicted neutral: "
              f"{sum(g == 'negative' and p == 'neutral' for g, p in zip([r[2] for r in dev], pred))}")
        if key.startswith("D:"):
            print("  D feature count:", len(m.vectorizer.vocabulary_))

with open(os.path.join(OUT, "part3_baseline_dev_errors.tsv")) as f:
    errors = list(csv.DictReader(f, delimiter="\t"))
fixed = sum(r["improved"] == r["gold"] for r in errors)
print(f"  baseline dev errors {len(errors)}, fixed by improved system {fixed}")
for sid in cw.ERROR_EXAMPLES:
    r = [x for x in errors if x["id"] == sid][0]
    print(f"  {sid}: gold {r['gold']}, baseline {r['baseline']}, improved {r['improved']}")

from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(cw.ROBERTA_DIR)
lengths = [len(tok(r[1])["input_ids"]) for r in train]
print(f"  training sentences longer than {cw.MAX_LENGTH} tokens: {sum(n > cw.MAX_LENGTH for n in lengths)}; "
      f"steps = {cw.EPOCHS} x {-(-len(train) // cw.BATCH_SIZE)} = {cw.EPOCHS * -(-len(train) // cw.BATCH_SIZE)}")

# Bootstrap standard error of macro-F1 on dev and test, from the confusion matrices written
# by code.py (macro-F1 depends only on the (gold, predicted) pairs).
import random  # noqa: E402

blocks = open(os.path.join(OUT, "part3_confusion.csv")).read().strip().split("\n\n")
rng = random.Random(0)
for block in blocks:
    lines = block.strip().split("\n")
    title = lines[0].split(" (")[0]
    pairs = []
    for line in lines[2:]:
        cells = line.split(",")
        for pred, n in zip(cw.CLASSES, cells[1:]):
            pairs += [(cells[0], pred)] * int(n)
    point = cw.macro_f1([g for g, p in pairs], [p for g, p in pairs])
    samples = []
    for _ in range(1000):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        samples.append(cw.macro_f1([g for g, p in s], [p for g, p in s]))
    print(f"  {title}: macro-F1 {point:.3f}, bootstrap s.e. {statistics.stdev(samples):.3f} (n={len(pairs)})")

# Most common tokens by verse rate in each corpus (token analysis, "most concentrated")
for c in sorted(counts):
    ds = [set(d) for n, d in zip(names, docs) if n == c]
    common = Counter(t for d in ds for t in d).most_common(3)
    print(f"  {c} most common tokens by verse rate:", [(t, round(pct(v, len(ds)), 1)) for t, v in common])

# RoBERTa dev predictions from the saved model: confusion and the quoted error examples
model_r = cw.RobertaClassifier().fit([], [])
dev_pred = model_r.predict([r[1] for r in dev])
pairs = Counter((r[2], p) for r, p in zip(dev, dev_pred))
print("  RoBERTa dev confusion (gold, pred):", dict(pairs))
wrong = sum(v for (g, p), v in pairs.items() if g != p)
boundary = pairs[("positive", "neutral")] + pairs[("negative", "neutral")] + \
    pairs[("neutral", "positive")] + pairs[("neutral", "negative")]
print(f"  RoBERTa dev errors {wrong}, on the neutral/polar boundary {boundary} ({pct(boundary, wrong):.0f}%)")
for r, p in zip(dev, dev_pred):
    if r[0] in {"s191973", "s208187"}:
        print(f"  {r[0]} gold {r[2]}, RoBERTa {p}: {r[1]}")
