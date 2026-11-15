"""
TTDS Coursework 2 (2026/27)

One script that produces every submitted result:
  Part 1  IR evaluation           -> ir_eval.csv (+ outputs/ir_significance.csv)
  Part 2  Text analysis (MI, chi2, LDA)  -> outputs/part2_*.csv / .txt
  Part 3  Sentiment classification       -> classification.csv (+ outputs/part3_*)

Usage:
  python pipeline.py            # run every part
  python pipeline.py 1          # run only Part 1 (also 2, 3, or e.g. "1 3")

Input files are expected in data/ (see DATA_DIR below).
"""

import csv
import math
import os
import re
import sys
from collections import defaultdict

DATA_DIR = "data"
OUT_DIR = "outputs"


def fmt(x):
    """Format a score with exactly 3 decimal places, e.g. 0.046317 -> '0.046'."""
    return f"{x:.3f}"


# =============================================================================
# PART 1: IR EVALUATION
# =============================================================================
#
# Measures (all implemented by hand; only the t-test uses scipy):
#   P@10, R@50, r-precision and AP treat every judged document as relevant
#   (grades 1, 2 and 3 all count as 1). nDCG uses the graded relevance and the
#   Lecture 9 definition:
#       DCG@k  = rel_1 + sum_{i=2..k} rel_i / log2(i)
#       iDCG@k = DCG@k of the ideal ranking (all judged docs sorted by grade)
#       nDCG@k = DCG@k / iDCG@k

def load_system_results(path):
    """Return {system: {query: [doc ids in rank order]}}."""
    rows = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[int(r["system_number"])][int(r["query_number"])].append(
                (int(r["rank_of_doc"]), int(r["doc_number"])))
    # sort each ranking by rank, then keep only the doc ids
    results = {}
    for system, queries in rows.items():
        results[system] = {q: [doc for _, doc in sorted(docs)] for q, docs in queries.items()}
    return results


def load_qrels(path):
    """Return {query: {doc id: relevance grade}}."""
    qrels = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            qrels[int(r["query_id"])][int(r["doc_id"])] = int(r["relevance"])
    return qrels


def precision_at_k(ranking, relevant, k):
    return sum(1 for doc in ranking[:k] if doc in relevant) / k


def recall_at_k(ranking, relevant, k):
    return sum(1 for doc in ranking[:k] if doc in relevant) / len(relevant)


def r_precision(ranking, relevant):
    """Precision at rank r, where r is the number of relevant documents."""
    return precision_at_k(ranking, relevant, len(relevant))


def average_precision(ranking, relevant):
    """Mean of P@i over the ranks i of relevant retrieved docs, divided by ALL relevant docs."""
    hits = 0
    total = 0.0
    for i, doc in enumerate(ranking, start=1):
        if doc in relevant:
            hits += 1
            total += hits / i
    return total / len(relevant)


def dcg(gains, k):
    """Lecture 9 DCG: the first gain is not discounted, gain i (i >= 2) is divided by log2(i)."""
    score = 0.0
    for i, gain in enumerate(gains[:k], start=1):
        score += gain if i == 1 else gain / math.log2(i)
    return score


def ndcg_at_k(ranking, grades, k):
    gains = [grades.get(doc, 0) for doc in ranking]
    ideal_gains = sorted(grades.values(), reverse=True)
    ideal = dcg(ideal_gains, k)
    return dcg(gains, k) / ideal if ideal > 0 else 0.0


IR_METRICS = ["P@10", "R@50", "r-precision", "AP", "nDCG@10", "nDCG@20"]


def evaluate_query(ranking, grades):
    """All six scores for one ranking. `grades` maps relevant doc -> grade."""
    relevant = set(grades)
    return {
        "P@10": precision_at_k(ranking, relevant, 10),
        "R@50": recall_at_k(ranking, relevant, 50),
        "r-precision": r_precision(ranking, relevant),
        "AP": average_precision(ranking, relevant),
        "nDCG@10": ndcg_at_k(ranking, grades, 10),
        "nDCG@20": ndcg_at_k(ranking, grades, 20),
    }


def check_ir_metrics():
    """Sanity checks against the worked examples in the Lecture 9 slides."""
    # AP example: relevant docs at ranks 1, 2, 5, 9 (4 relevant in total) -> 3.04 / 4 = 0.76
    ranking = list(range(1, 11))
    assert round(average_precision(ranking, {1, 2, 5, 9}), 2) == 0.76
    # AP example: relevant at ranks 3 and 7, but 3 relevant in total -> 0.62 / 3 = 0.207
    assert abs(average_precision(ranking, {3, 7, 99}) - 0.207) < 0.002  # slide rounds 1/3+2/7 to 0.62
    # DCG table: gains 3,2,3,0,0,1,2,2,3,0 -> DCG@10 = 9.61, nDCG@10 = 0.88
    gains = [3, 2, 3, 0, 0, 1, 2, 2, 3, 0]
    assert round(dcg(gains, 10), 2) == 9.61
    grades = {doc: g for doc, g in zip(ranking, gains) if g > 0}
    assert round(ndcg_at_k(ranking, grades, 10), 2) == 0.88
    assert round(ndcg_at_k(ranking, grades, 5), 2) == 0.71


def run_part1():
    from scipy import stats

    check_ir_metrics()
    results = load_system_results(os.path.join(DATA_DIR, "systemresults.csv"))
    qrels = load_qrels(os.path.join(DATA_DIR, "qrels.csv"))

    # scores[system][metric] = list of per-query scores (queries in order 1..10)
    scores = {s: {m: [] for m in IR_METRICS} for s in sorted(results)}

    with open("ir_eval.csv", "w", newline="") as f:
        f.write("system_number,query_number," + ",".join(IR_METRICS) + "\n")
        for system in sorted(results):
            for query in sorted(results[system]):
                row = evaluate_query(results[system][query], qrels[query])
                for m in IR_METRICS:
                    scores[system][m].append(row[m])
                f.write(f"{system},{query}," + ",".join(fmt(row[m]) for m in IR_METRICS) + "\n")
            means = [sum(scores[system][m]) / len(scores[system][m]) for m in IR_METRICS]
            f.write(f"{system},mean," + ",".join(fmt(x) for x in means) + "\n")

    # Significance: for each metric, compare the best system against the second best
    # with a two-tailed paired t-test over the 10 queries (alpha = 0.05).
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "ir_significance.csv"), "w", newline="") as f:
        f.write("metric,best_system,best_mean,second_system,second_mean,t,p_value,significant\n")
        print("\nPart 1: best vs second-best system per metric (paired two-tailed t-test)")
        for m in IR_METRICS:
            ranked = sorted(scores, key=lambda s: sum(scores[s][m]), reverse=True)
            best, second = ranked[0], ranked[1]
            t, p = stats.ttest_rel(scores[best][m], scores[second][m])
            mean_b = sum(scores[best][m]) / 10
            mean_s = sum(scores[second][m]) / 10
            sig = "yes" if p < 0.05 else "no"
            f.write(f"{m},{best},{fmt(mean_b)},{second},{fmt(mean_s)},{t:.3f},{p:.3f},{sig}\n")
            print(f"  {m:12s} best=S{best} ({mean_b:.3f})  2nd=S{second} ({mean_s:.3f})  "
                  f"p={p:.3f}  significant={sig}")


# =============================================================================
# PART 2: TEXT ANALYSIS (MI, chi-squared, LDA)
# =============================================================================
#
# Each verse is one document. Preprocessing (reused from Coursework 1):
#   tokenise into runs of letters/digits, case-fold, remove the course stopword
#   list (englishST.txt). No stemming, so that the top-word tables stay readable.
# Tokens that appear in fewer than MIN_DOCS verses (over all three corpora) are
# ignored for the MI / chi-squared rankings.

CORPORA_FILE = os.path.join(DATA_DIR, "bible_and_quran.tsv")
STOPWORDS_FILE = os.path.join(DATA_DIR, "englishST.txt")
MIN_DOCS = 10
TOKEN_RE = re.compile(r"[^\W_]+")  # runs of letters/digits


def load_stopwords(path=STOPWORDS_FILE):
    with open(path, encoding="utf-8") as f:
        return {line.strip().lower() for line in f if line.strip()}


def preprocess(text, stopwords):
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in stopwords]


def load_corpora(path=CORPORA_FILE):
    """Return parallel lists: corpus name of each verse, and its raw text."""
    names, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            name, text = line.split("\t", 1)
            names.append(name.strip())
            texts.append(text)
    return names, texts


def mutual_information(n11, n10, n01, n00):
    """MI in bits (Manning et al. 2008 / Lecture 15). A term with a zero count contributes 0.

    n11: target docs containing the term     n10: non-target docs containing the term
    n01: target docs without the term        n00: non-target docs without the term
    """
    n = n11 + n10 + n01 + n00
    n1_ = n11 + n10  # docs containing the term
    n0_ = n01 + n00  # docs not containing the term
    n_1 = n11 + n01  # target docs
    n_0 = n10 + n00  # non-target docs
    total = 0.0
    for count, row, col in [(n11, n1_, n_1), (n01, n0_, n_1), (n10, n1_, n_0), (n00, n0_, n_0)]:
        if count > 0:
            total += (count / n) * math.log2(n * count / (row * col))
    return total


def chi_squared(n11, n10, n01, n00):
    """Chi-squared statistic for the 2x2 table (Lecture 15)."""
    n = n11 + n10 + n01 + n00
    denominator = (n11 + n01) * (n11 + n10) * (n10 + n00) * (n01 + n00)
    if denominator == 0:
        return 0.0
    return n * (n11 * n00 - n10 * n01) ** 2 / denominator


def check_mi_chi2():
    """Lecture 15 worked example: term in 80/100 docs of A and 20/100 docs of B."""
    assert round(mutual_information(80, 20, 20, 80), 3) == 0.278
    assert round(chi_squared(80, 20, 20, 80), 3) == 72.0


def token_scores(doc_tokens, names, target, min_docs=MIN_DOCS):
    """MI, chi2 and the four counts for every token, with `target` vs the other corpora."""
    n_target = sum(1 for c in names if c == target)
    n_other = len(names) - n_target
    df_target = defaultdict(int)  # verses in the target corpus that contain the token
    df_other = defaultdict(int)   # verses in the other corpora that contain the token
    for tokens, corpus in zip(doc_tokens, names):
        for t in set(tokens):
            if corpus == target:
                df_target[t] += 1
            else:
                df_other[t] += 1

    rows = []
    for t in set(df_target) | set(df_other):
        n11, n10 = df_target[t], df_other[t]
        if n11 + n10 < min_docs:
            continue
        n01, n00 = n_target - n11, n_other - n10
        rows.append({
            "token": t,
            "mi": mutual_information(n11, n10, n01, n00),
            "chi2": chi_squared(n11, n10, n01, n00),
            "n11": n11, "n10": n10, "n01": n01, "n00": n00,
            "rate_target": n11 / n_target,  # fraction of target verses with the token
            "rate_other": n10 / n_other,    # fraction of other verses with the token
        })
    return rows


def run_lda(doc_tokens, names, num_topics=20, seed=0, passes=30, iterations=400, batch=True):
    """Train ONE LDA model on all verses; return the model, topic distributions,
    per-corpus topic averages and the c_v topic coherence.

    Settings (gensim LdaModel): 20 topics, random_state=0, passes=30, iterations=400,
    alpha and eta learned from the data ("auto"), and BATCH training (update_every=0,
    chunksize = whole corpus) instead of gensim's default online updates (batch=False,
    which updates the model after every chunk of 2,000 verses). Tokens in fewer than
    MIN_DOCS verses are dropped from the dictionary. run_part2() compares the two
    (outputs/part2_lda_online_vs_batch.csv).
    """
    from gensim.corpora import Dictionary
    from gensim.models import CoherenceModel, LdaModel

    dictionary = Dictionary(doc_tokens)
    dictionary.filter_extremes(no_below=MIN_DOCS, no_above=1.0, keep_n=None)
    bows = [dictionary.doc2bow(tokens) for tokens in doc_tokens]
    if batch:
        updates = dict(update_every=0, chunksize=len(bows))
    else:
        updates = dict(update_every=1, chunksize=2000)  # gensim's default (online)
    lda = LdaModel(corpus=bows, id2word=dictionary, num_topics=num_topics,
                   random_state=seed, passes=passes, iterations=iterations,
                   alpha="auto", eta="auto", **updates)
    coherence = CoherenceModel(model=lda, texts=doc_tokens, dictionary=dictionary,
                               coherence="c_v", processes=1).get_coherence()

    # theta[d][k]: full topic distribution of verse d (minimum_probability=0 keeps all 20)
    theta = []
    for bow in bows:
        dist = [0.0] * num_topics
        for k, p in lda.get_document_topics(bow, minimum_probability=0):
            dist[k] = p
        theta.append(dist)

    # average topic probability per corpus = sum over its verses / number of its verses
    averages = {}
    for corpus in sorted(set(names)):
        rows = [theta[d] for d in range(len(names)) if names[d] == corpus]
        averages[corpus] = [sum(r[k] for r in rows) / len(rows) for k in range(num_topics)]
    return lda, theta, averages, coherence


def write_lda_summary(f, name, lda, averages, coherence):
    """One row per corpus: its top topic, that topic's average and top words."""
    print(f"  LDA {name} training: c_v coherence = {coherence:.3f}")
    for corpus, avg in averages.items():
        k = max(range(len(avg)), key=lambda t: avg[t])
        words = " ".join(w for w, _ in lda.show_topic(k, 8))
        f.write(f"{name},{coherence:.3f},{corpus},{k},{avg[k]:.3f},{words}\n")


def run_part2():
    check_mi_chi2()
    os.makedirs(OUT_DIR, exist_ok=True)
    stopwords = load_stopwords()
    names, texts = load_corpora()
    doc_tokens = [preprocess(t, stopwords) for t in texts]
    corpora = sorted(set(names))
    print("\nPart 2: verses per corpus:", {c: names.count(c) for c in corpora})

    # --- MI and chi-squared: one ranked list per corpus per method ---
    for target in corpora:
        rows = token_scores(doc_tokens, names, target)
        for method in ["mi", "chi2"]:
            ranked = sorted(rows, key=lambda r: (-r[method], r["token"]))
            with open(os.path.join(OUT_DIR, f"part2_{method}_{target}.csv"), "w") as f:
                f.write("token,score\n")
                for r in ranked:
                    f.write(f"{r['token']},{r[method]:.6f}\n")
            # top 10 with counts and rates, for the report tables
            with open(os.path.join(OUT_DIR, f"part2_{method}_{target}_top10.csv"), "w") as f:
                f.write("rank,token,score,n11,n10,n01,n00,rate_target,rate_other\n")
                for i, r in enumerate(ranked[:10], start=1):
                    f.write(f"{i},{r['token']},{r[method]:.4f},{r['n11']},{r['n10']},{r['n01']},"
                            f"{r['n00']},{r['rate_target']:.4f},{r['rate_other']:.4f}\n")
            print(f"  {target} {method:4s}: " + ", ".join(r["token"] for r in ranked[:10]))

    # --- LDA with 20 topics on all verses ---
    lda, theta, averages, coherence = run_lda(doc_tokens, names)

    # Why batch training: compare with gensim's default online training (all else equal)
    online_lda, _, online_averages, online_coherence = run_lda(doc_tokens, names, batch=False)
    with open(os.path.join(OUT_DIR, "part2_lda_online_vs_batch.csv"), "w") as f:
        f.write("training,c_v,corpus,top_topic,average,top_words\n")
        write_lda_summary(f, "online", online_lda, online_averages, online_coherence)
        write_lda_summary(f, "batch", lda, averages, coherence)

    with open(os.path.join(OUT_DIR, "part2_lda_corpus_topic_averages.csv"), "w") as f:
        f.write("topic," + ",".join(corpora) + ",top_words\n")
        for k in range(lda.num_topics):
            words = " ".join(w for w, _ in lda.show_topic(k, 10))
            f.write(f"{k}," + ",".join(f"{averages[c][k]:.4f}" for c in corpora) + f",{words}\n")

    with open(os.path.join(OUT_DIR, "part2_lda_topics.txt"), "w") as f:
        for corpus in corpora:
            top3 = sorted(range(lda.num_topics), key=lambda k: -averages[corpus][k])[:3]
            f.write(f"=== {corpus}: top 3 topics {top3} ===\n")
            for k in top3:
                f.write(f"Topic {k} (average probability {averages[corpus][k]:.4f})\n")
                for w, p in lda.show_topic(k, 10):
                    f.write(f"  {w}\t{p:.4f}\n")
            f.write("\n")
        # the 5 verses with the highest probability for each topic, to help label topics
        f.write("=== Highest-probability verses per topic ===\n")
        # (overall, then the top 3 within each corpus)
        for k in range(lda.num_topics):
            f.write(f"Topic {k}: " + " ".join(w for w, _ in lda.show_topic(k, 10)) + "\n")
            ranked = sorted(range(len(texts)), key=lambda d: -theta[d][k])
            best = ranked[:5]
            for corpus in corpora:
                best += [d for d in ranked if names[d] == corpus and d not in best][:3]
            for d in best:
                f.write(f"  [{names[d]} {theta[d][k]:.3f}] {texts[d][:200]}\n")
    for corpus in corpora:
        top = max(range(lda.num_topics), key=lambda k: averages[corpus][k])
        print(f"  LDA top topic for {corpus}: {top} ({averages[corpus][top]:.3f})")


# =============================================================================
# PART 3: SENTIMENT CLASSIFICATION
# =============================================================================
#
# Data: train.tsv (8,000 DynaSent sentences) is shuffled with SEED and split
# 80% train / 20% dev. Everything (vocabulary, IDF, hyperparameters, the choice
# of the improved system) is decided on these two splits only. The test set is
# used once at the very end (if data/test.tsv exists).

TRAIN_FILE = os.path.join(DATA_DIR, "train.tsv")
TEST_FILE = os.path.join(DATA_DIR, "test.tsv")
SEED = 0
DEV_FRACTION = 0.2
CLASSES = ["positive", "negative", "neutral"]   # order used in classification.csv
SHORT = {"positive": "pos", "negative": "neg", "neutral": "neu"}


def load_tsv(path):
    """Return a list of (id, text, sentiment) from a tab-separated file with a header."""
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for r in reader:
            rows.append((r["id"], r["text"], r["sentiment"].strip()))
    return rows


def split_train_dev(rows):
    import random
    rows = list(rows)
    random.Random(SEED).shuffle(rows)
    n_dev = int(len(rows) * DEV_FRACTION)
    return rows[n_dev:], rows[:n_dev]


def per_class_scores(gold, pred):
    """Precision, recall, F1 for each class plus their macro-averages. 0/0 counts as 0."""
    scores = {}
    for c in CLASSES:
        tp = sum(1 for g, p in zip(gold, pred) if g == c and p == c)
        n_pred = sum(1 for p in pred if p == c)
        n_gold = sum(1 for g in gold if g == c)
        precision = tp / n_pred if n_pred else 0.0
        recall = tp / n_gold if n_gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores[c] = (precision, recall, f1)
    scores["macro"] = tuple(sum(scores[c][i] for c in CLASSES) / len(CLASSES) for i in range(3))
    return scores


def scores_to_fields(scores):
    """The 12 numbers of one classification.csv row, in the required order."""
    fields = []
    for c in CLASSES + ["macro"]:
        fields += [fmt(x) for x in scores[c]]
    return fields


# --- Baseline (Lab 8): punctuation stripped, lower-cased, whitespace split, raw word
# counts (BOW) with an OOV column, and an SVM with C=1000 (sklearn SVC, default RBF kernel).

PUNCTUATION_RE = re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]")


def baseline_tokenise(text):
    return PUNCTUATION_RE.sub("", text).lower().split()


def build_vocab(token_lists):
    """word -> column id, built from the TRAINING split only. Last column = out-of-vocabulary."""
    vocab = sorted({w for tokens in token_lists for w in tokens})
    word2id = {w: i for i, w in enumerate(vocab)}
    word2id["<OOV>"] = len(word2id)
    return word2id


def bow_matrix(token_lists, word2id):
    """Sparse count matrix: one row per sentence, one column per vocabulary word (+ OOV)."""
    from scipy.sparse import dok_matrix
    X = dok_matrix((len(token_lists), len(word2id)))
    oov = word2id["<OOV>"]
    for i, tokens in enumerate(token_lists):
        for w in tokens:
            X[i, word2id.get(w, oov)] += 1
    return X.tocsr()


class BaselineSVM:
    def fit(self, texts, labels):
        from sklearn.svm import SVC
        tokens = [baseline_tokenise(t) for t in texts]
        self.word2id = build_vocab(tokens)
        self.model = SVC(C=1000, random_state=SEED)
        self.model.fit(bow_matrix(tokens, self.word2id), labels)
        return self

    def predict(self, texts):
        tokens = [baseline_tokenise(t) for t in texts]
        return list(self.model.predict(bow_matrix(tokens, self.word2id)))


# --- Classical improvements (intermediate steps, compared on dev) ---------------------
#
# tokenise_v2: lower-case, "n't" -> " not", keep "!" and "?" as tokens (the baseline
# deletes them, but "!!" carries sentiment), keep words with apostrophes together.

NEGATORS = {"not", "no", "never", "nothing", "nobody", "none", "nor", "cannot", "without"}


def tokenise_v2(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"n't\b", " not", text)
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[!?]", text)


def tokenise_negation(text):
    """tokenise_v2, plus a NOT_ prefix on the (up to) 3 words after a negator,
    so that "not happy" and "happy" become different features."""
    out, left = [], 0
    for t in tokenise_v2(text):
        if t in NEGATORS:
            out.append(t)
            left = 3
        elif t in "!?":
            out.append(t)
            left = 0
        elif left > 0:
            out.append("NOT_" + t)
            left -= 1
        else:
            out.append(t)
    return out


class SklearnTextClassifier:
    """A vectoriser (vocabulary/IDF fitted on the training split) + a linear classifier."""

    def __init__(self, vectorizer, classifier):
        self.vectorizer, self.classifier = vectorizer, classifier

    def fit(self, texts, labels):
        self.classifier.fit(self.vectorizer.fit_transform(texts), labels)
        return self

    def predict(self, texts):
        return list(self.classifier.predict(self.vectorizer.transform(texts)))


def classical_systems():
    """The classical systems compared on dev (one change at a time, see the report)."""
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC

    def counts():
        return CountVectorizer(tokenizer=baseline_tokenise, lowercase=False, token_pattern=None)

    def tfidf(tokeniser):
        return TfidfVectorizer(tokenizer=tokeniser, lowercase=False, token_pattern=None,
                               ngram_range=(1, 2), sublinear_tf=True)

    return {
        "A: BOW counts + LinearSVC C=0.1": lambda: SklearnTextClassifier(
            counts(), LinearSVC(C=0.1, random_state=SEED)),
        "B: BOW counts + LogReg C=1": lambda: SklearnTextClassifier(
            counts(), LogisticRegression(C=1, max_iter=2000)),
        "C: new tokeniser + tf-idf 1-2 grams + LogReg C=10": lambda: SklearnTextClassifier(
            tfidf(tokenise_v2), LogisticRegression(C=10, max_iter=2000)),
        "D: C + balanced class weights": lambda: SklearnTextClassifier(
            tfidf(tokenise_v2), LogisticRegression(C=10, max_iter=2000, class_weight="balanced")),
        "E: D + negation marking": lambda: SklearnTextClassifier(
            tfidf(tokenise_negation),
            LogisticRegression(C=10, max_iter=2000, class_weight="balanced")),
    }


# --- Improved system: fine-tuned RoBERTa ----------------------------------------------
#
# Pretrained model: "roberta-base" (Liu et al., 2019) from HuggingFace, i.e. the plain
# pretrained checkpoint, NOT a model already fine-tuned for sentiment. A classification
# head is added and the whole model is fine-tuned on the TRAINING split only:
# AdamW (lr 2e-5, weight decay 0.01), 10% linear warm-up then linear decay, batch 32,
# max 128 tokens, 3 epochs (fixed in advance; the final epoch is kept). The dev split
# is only used to report scores. Training takes ~10 minutes on an Apple M5 (MPS).
# The fine-tuned model is saved to ROBERTA_DIR and re-used on later runs, so the
# test set is evaluated with exactly the same model.

ROBERTA_CHECKPOINT = "roberta-base"
ROBERTA_REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"  # exact HuggingFace version used
ROBERTA_DIR = os.path.join("models", "roberta_sentiment")
BATCH_SIZE = 32
MAX_LENGTH = 128
EPOCHS = 3


def set_torch_seeds():
    import random
    import numpy as np
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(SEED)


def torch_device():
    import torch
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def finetune_roberta(train_texts, train_labels, dev_texts=None, dev_labels=None):
    """Fine-tune roberta-base for 3 epochs; print dev macro-F1 after each epoch."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    set_torch_seeds()
    device = torch_device()
    label2id = {label: i for i, label in enumerate(CLASSES)}
    tokenizer = AutoTokenizer.from_pretrained(ROBERTA_CHECKPOINT, revision=ROBERTA_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        ROBERTA_CHECKPOINT, revision=ROBERTA_REVISION, num_labels=len(CLASSES), label2id=label2id,
        id2label={i: label for label, i in label2id.items()}).to(device)

    encoded = tokenizer(train_texts, padding="max_length", truncation=True,
                        max_length=MAX_LENGTH, return_tensors="pt")
    targets = torch.tensor([label2id[label] for label in train_labels])
    dataset = TensorDataset(encoded["input_ids"], encoded["attention_mask"], targets)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = EPOCHS * len(loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    with open(os.path.join(OUT_DIR, "part3_roberta_epochs.csv"), "w") as f:
        f.write("epoch,dev_macro_f1\n")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for input_ids, attention_mask, labels in loader:
            optimizer.zero_grad()
            loss = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device),
                         labels=labels.to(device)).loss
            loss.backward()
            optimizer.step()
            scheduler.step()
        if dev_texts is not None:  # dev scores are only reported, never used for training
            dev_f1 = per_class_scores(dev_labels, predict_roberta(model, tokenizer, dev_texts))
            print(f"  RoBERTa epoch {epoch}: dev macro-F1 = {dev_f1['macro'][2]:.3f}")
            with open(os.path.join(OUT_DIR, "part3_roberta_epochs.csv"), "a") as f:
                f.write(f"{epoch},{fmt(dev_f1['macro'][2])}\n")
    return model, tokenizer


def predict_roberta(model, tokenizer, texts):
    import torch
    device = next(model.parameters()).device
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = tokenizer(texts[start:start + BATCH_SIZE], padding=True, truncation=True,
                              max_length=MAX_LENGTH, return_tensors="pt").to(device)
            ids = model(**batch).logits.argmax(dim=1).tolist()
            predictions += [model.config.id2label[i] for i in ids]
    return predictions


class RobertaClassifier:
    def fit(self, texts, labels, dev_texts=None, dev_labels=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        if os.path.isdir(ROBERTA_DIR):  # re-use the model fine-tuned on an earlier run
            print(f"  loading fine-tuned RoBERTa from {ROBERTA_DIR}")
            self.tokenizer = AutoTokenizer.from_pretrained(ROBERTA_DIR)
            self.model = AutoModelForSequenceClassification.from_pretrained(ROBERTA_DIR)
            self.model.to(torch_device())
        else:
            self.model, self.tokenizer = finetune_roberta(texts, labels, dev_texts, dev_labels)
            self.model.save_pretrained(ROBERTA_DIR)
            self.tokenizer.save_pretrained(ROBERTA_DIR)
        return self

    def predict(self, texts):
        return predict_roberta(self.model, self.tokenizer, texts)


# --- Error analysis helpers -------------------------------------------------------------

def confusion_matrix(gold, pred):
    """counts[g][p] = number of sentences with gold label g predicted as p."""
    counts = {g: {p: 0 for p in CLASSES} for g in CLASSES}
    for g, p in zip(gold, pred):
        counts[g][p] += 1
    return counts


def write_confusion(f, name, gold, pred):
    counts = confusion_matrix(gold, pred)
    f.write(f"{name} (rows = gold, columns = predicted)\n")
    f.write("gold\\pred," + ",".join(CLASSES) + "\n")
    for g in CLASSES:
        f.write(g + "," + ",".join(str(counts[g][p]) for p in CLASSES) + "\n")
    f.write("\n")


# The three baseline dev errors discussed in the report.
ERROR_EXAMPLES = ["s901352", "s757037", "s158075"]


def run_part3():
    os.makedirs(OUT_DIR, exist_ok=True)
    train, dev = split_train_dev(load_tsv(TRAIN_FILE))
    test = load_tsv(TEST_FILE) if os.path.exists(TEST_FILE) else None
    splits = {"train": train, "dev": dev, "test": test}
    texts = {name: [r[1] for r in rows] for name, rows in splits.items() if rows}
    gold = {name: [r[2] for r in rows] for name, rows in splits.items() if rows}
    print(f"\nPart 3: {len(train)} train / {len(dev)} dev / "
          f"{len(test) if test else 'no'} test sentences")

    # 1) Baseline and improved system, both trained on the training split only.
    baseline = BaselineSVM().fit(texts["train"], gold["train"])
    improved = RobertaClassifier().fit(texts["train"], gold["train"], texts["dev"], gold["dev"])
    systems = {"baseline": baseline, "improved": improved}
    predictions = {(s, split): systems[s].predict(texts[split])
                   for s in systems for split in texts}

    # 2) classification.csv in the required format
    with open("classification.csv", "w", newline="") as f:
        f.write("system,split,p-pos,r-pos,f-pos,p-neg,r-neg,f-neg,p-neu,r-neu,f-neu,"
                "p-macro,r-macro,f-macro\n")
        for s in systems:
            for split in ["train", "dev", "test"]:
                if split in texts:
                    fields = scores_to_fields(per_class_scores(gold[split], predictions[(s, split)]))
                else:  # test set not released yet: placeholder zeros (replaced once it is)
                    print(f"  WARNING: {TEST_FILE} not found, writing zeros for {s},test")
                    fields = ["0"] * 12
                f.write(f"{s},{split}," + ",".join(fields) + "\n")
    for s in systems:
        for split in texts:
            print(f"  {s:8s} {split:5s} macro-F1 = "
                  f"{per_class_scores(gold[split], predictions[(s, split)])['macro'][2]:.3f}")

    # 3) Dev comparison of all systems tried (same 1,600 dev sentences for every system)
    with open(os.path.join(OUT_DIR, "part3_dev_comparison.csv"), "w") as f:
        f.write("system,train_macro_f1,dev_macro_f1,dev_f_pos,dev_f_neg,dev_f_neu\n")

        def write_row(name, train_pred, dev_pred):
            tr = per_class_scores(gold["train"], train_pred)
            dv = per_class_scores(gold["dev"], dev_pred)
            f.write(f"{name},{fmt(tr['macro'][2])},{fmt(dv['macro'][2])},"
                    + ",".join(fmt(dv[c][2]) for c in CLASSES) + "\n")
            print(f"  {name:55s} dev macro-F1 = {dv['macro'][2]:.3f}")

        write_row("Baseline: BOW counts + SVC (RBF) C=1000",
                  predictions[("baseline", "train")], predictions[("baseline", "dev")])
        for name, make in classical_systems().items():
            model = make().fit(texts["train"], gold["train"])
            write_row(name, model.predict(texts["train"]), model.predict(texts["dev"]))
        write_row("Improved: fine-tuned roberta-base",
                  predictions[("improved", "train")], predictions[("improved", "dev")])

    # 4) Error analysis material: confusion matrices and all baseline dev errors
    with open(os.path.join(OUT_DIR, "part3_confusion.csv"), "w") as f:
        for s in systems:
            for split in texts:
                if split != "train":
                    write_confusion(f, f"{s} {split}", gold[split], predictions[(s, split)])
    with open(os.path.join(OUT_DIR, "part3_baseline_dev_errors.tsv"), "w") as f:
        f.write("id\tgold\tbaseline\timproved\ttext\n")
        for i, row in enumerate(dev):
            b, imp = predictions[("baseline", "dev")][i], predictions[("improved", "dev")][i]
            if b != row[2]:
                f.write(f"{row[0]}\t{row[2]}\t{b}\t{imp}\t{row[1]}\n")
    print("  Error examples (id, gold, baseline, improved):")
    for i, row in enumerate(dev):
        if row[0] in ERROR_EXAMPLES:
            print(f"    {row[0]} {row[2]} {predictions[('baseline', 'dev')][i]} "
                  f"{predictions[('improved', 'dev')][i]}: {row[1]}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    parts = sys.argv[1:] or ["1", "2", "3"]
    if "1" in parts:
        run_part1()
    if "2" in parts:
        run_part2()
    if "3" in parts:
        run_part3()
