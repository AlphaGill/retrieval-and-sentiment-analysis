"""Scratch: classical improvement ladder on the dev split (not submitted)."""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import code as cw
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.svm import LinearSVC, SVC
from sklearn.linear_model import LogisticRegression

rows = cw.load_tsv(cw.TRAIN_FILE)
tr, dv = cw.split_train_dev(rows)
Xtr, ytr = [r[1] for r in tr], [r[2] for r in tr]
Xdv, ydv = [r[1] for r in dv], [r[2] for r in dv]

def tok_v2(text):
    """lowercase, split n't, keep ! ? and emoticons as tokens, words with apostrophes"""
    text = text.lower().replace("’", "'")
    text = re.sub(r"n't\b", " not", text)
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[!?]", text)

NEG = {"not", "no", "never", "nothing", "nobody", "none", "nor", "cannot", "without"}
def tok_neg(text):
    """tok_v2 + mark the 3 words after a negator with a NOT_ prefix"""
    out, left = [], 0
    for t in tok_v2(text):
        if t in NEG:
            out.append(t); left = 3
        elif left > 0 and t not in "!?":
            out.append("NOT_" + t); left -= 1
        else:
            out.append(t); left = 0 if t in "!?" else left
    return out

def run(name, vec, clf):
    A = vec.fit_transform(Xtr); B = vec.transform(Xdv)
    clf.fit(A, ytr)
    s_tr = cw.per_class_scores(ytr, list(clf.predict(A)))["macro"][2]
    s = cw.per_class_scores(ydv, list(clf.predict(B)))
    print(f"{name:60s} train={s_tr:.3f} dev={s['macro'][2]:.3f}  " +
          " ".join(f"{c[:3]}={s[c][2]:.3f}" for c in cw.CLASSES), flush=True)

base = dict(tokenizer=cw.baseline_tokenise, lowercase=False, token_pattern=None)
run("baseline-equivalent counts + SVC rbf C=1000", CountVectorizer(**base), SVC(C=1000))
for C in [0.01, 0.1, 1]:
    run(f"counts + LinearSVC C={C}", CountVectorizer(**base), LinearSVC(C=C))
for C in [1, 10]:
    run(f"counts + SVC rbf C={C}", CountVectorizer(**base), SVC(C=C))
for C in [0.1, 1, 10]:
    run(f"counts + LogReg C={C}", CountVectorizer(**base), LogisticRegression(C=C, max_iter=2000))
v2 = dict(tokenizer=tok_v2, lowercase=False, token_pattern=None)
for C in [0.1, 1, 10]:
    run(f"tok_v2 tfidf 1-2gram + LogReg C={C}", TfidfVectorizer(**v2, ngram_range=(1, 2), sublinear_tf=True, min_df=1), LogisticRegression(C=C, max_iter=2000))
for C in [0.1, 0.3, 1]:
    run(f"tok_v2 tfidf 1-2gram + LinearSVC C={C}", TfidfVectorizer(**v2, ngram_range=(1, 2), sublinear_tf=True), LinearSVC(C=C))
run("tok_v2 tfidf 1-2gram + LogReg C=10 balanced", TfidfVectorizer(**v2, ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))
run("tok_v2 tfidf 1-2gram + LinearSVC C=0.3 balanced", TfidfVectorizer(**v2, ngram_range=(1, 2), sublinear_tf=True), LinearSVC(C=0.3, class_weight="balanced"))
neg = dict(tokenizer=tok_neg, lowercase=False, token_pattern=None)
run("tok_neg tfidf 1-2gram + LogReg C=10 balanced", TfidfVectorizer(**neg, ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))
run("tok_v2 tfidf char 2-5 wb + LogReg C=10 balanced", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True), LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))
