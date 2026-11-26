"""
TTDS Coursework 2 

One script that produces every submitted result:
  Part 1  IR evaluation           -> ir_eval.csv (+ outputs/ir_significance.csv)
  Part 2  Text analysis (MI, chi2, LDA)  -> outputs/part2_*.csv / .txt
  Part 3  Sentiment classification       -> classification.csv (+ outputs/part3_*)

Usage (run from the folder that contains pipeline.py; all paths are relative to it):
  python pipeline.py            # run every part
  python pipeline.py 1          # run only Part 1 (also 2, 3, or e.g. "1 3")

Directory layout:
  pipeline.py
  data/                      input files: create this folder and put the coursework files in it
    systemresults.csv        Part 1: the ranked results of the 6 IR systems
    qrels.csv                Part 1: the relevance judgements
    bible_and_quran.tsv      Part 2: the OT, NT and Quran verses
    englishST.txt            Part 2: the stopword list
    train.tsv                Part 3: the labelled sentences (split here into train/dev)
    test.tsv                 Part 3: the labelled test sentences (required)
  models/roberta_sentiment/  Part 3: the fine-tuned RoBERTa model. Created on the first run
                             and re-used afterwards; delete this folder to fine-tune again.
  outputs/                   created automatically: extra tables and results used in the report
  ir_eval.csv                written by Part 1 (submission file)
  classification.csv         written by Part 3 (submission file)

Requirements: Python 3.12 with numpy, scipy, gensim, scikit-learn, torch and transformers.
On its first run Part 3 downloads roberta-base from HuggingFace and fine-tunes it
"""

import csv
import math
import os
import re
import string
import sys
from collections import defaultdict

DATA_DIR = "data"
OUT_DIR = "outputs"


def fmt(x):
    """Format a score with exactly 3 decimal places, e.g. 0.046317 -> '0.046'."""
    return f"{x:.3f}"


def mean(values):
    return sum(values) / len(values)


# =============================================================================
# PART 1: IR EVALUATION
# =============================================================================

# Measures (all implemented by hand; only the t-test uses scipy):
#   P@10, R@50, r-precision and AP treat every judged document as relevant
#   (grades 1, 2 and 3 all count as 1). 

def load_system_results(path):
    """Return {system: {query: [doc ids in rank order]}}."""
    # First collect (rank, doc) pairs for every system and query
    pairs = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for row in csv.DictReader(f):
            system = int(row["system_number"])
            query = int(row["query_number"])
            rank = int(row["rank_of_doc"])
            doc = int(row["doc_number"])
            pairs[system][query].append((rank, doc))

    # Then sort each list by rank and keep only the doc ids
    results = {}
    for system in pairs:
        results[system] = {}
        for query in pairs[system]:
            ranked_pairs = sorted(pairs[system][query])  # sorts by rank (first element)
            ranking = []
            for rank, doc in ranked_pairs:
                ranking.append(doc)
            results[system][query] = ranking
    return results


def load_qrels(path):
    """Return {query: {doc id: relevance grade}}."""
    qrels = defaultdict(dict)
    with open(path) as f:
        for row in csv.DictReader(f):
            query = int(row["query_id"])
            doc = int(row["doc_id"])
            qrels[query][doc] = int(row["relevance"])
    return qrels


def count_relevant(docs, relevant):
    """How many of the given docs are relevant."""
    count = 0
    for doc in docs:
        if doc in relevant:
            count += 1
    return count


def precision_at_k(ranking, relevant, k):
    return count_relevant(ranking[:k], relevant) / k


def recall_at_k(ranking, relevant, k):
    return count_relevant(ranking[:k], relevant) / len(relevant)


def r_precision(ranking, relevant):
    """Precision at rank r, where r is the number of relevant documents."""
    r = len(relevant)
    return precision_at_k(ranking, relevant, r)


def average_precision(ranking, relevant):
    """Mean of P@i over the ranks i of relevant retrieved docs, divided by ALL relevant docs."""
    hits = 0
    total = 0.0
    for i, doc in enumerate(ranking, start=1):
        if doc in relevant:
            hits += 1
            total += hits / i  # precision at rank i
    return total / len(relevant)


def dcg(gains, k):
    """Lecture 9 DCG: the first gain is not discounted, gain i (i >= 2) is divided by log2(i)."""
    score = 0.0
    for i, gain in enumerate(gains[:k], start=1):
        if i == 1:
            score += gain
        else:
            score += gain / math.log2(i)
    return score


def ndcg_at_k(ranking, grades, k):
    # gain of each retrieved doc = its relevance grade (0 if it was not judged relevant)
    gains = []
    for doc in ranking:
        gains.append(grades.get(doc, 0))

    # ideal ranking: all judged docs of the query, highest grade first
    ideal_gains = sorted(grades.values(), reverse=True)

    ideal = dcg(ideal_gains, k)
    if ideal == 0:
        return 0.0
    return dcg(gains, k) / ideal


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


def run_part1():
    from scipy import stats

    results = load_system_results(os.path.join(DATA_DIR, "systemresults.csv"))
    qrels = load_qrels(os.path.join(DATA_DIR, "qrels.csv"))
    systems = sorted(results)

    # scores[system][metric] = list of per-query scores (queries in order 1..10)
    scores = {}
    for system in systems:
        scores[system] = {}
        for metric in IR_METRICS:
            scores[system][metric] = []

    with open("ir_eval.csv", "w", newline="") as f:
        f.write("system_number,query_number," + ",".join(IR_METRICS) + "\n")
        for system in systems:
            for query in sorted(results[system]):
                row = evaluate_query(results[system][query], qrels[query])
                fields = []
                for metric in IR_METRICS:
                    scores[system][metric].append(row[metric])
                    fields.append(fmt(row[metric]))
                f.write(f"{system},{query}," + ",".join(fields) + "\n")

            # mean over the 10 queries (of the unrounded scores), rounded once at the end
            mean_fields = []
            for metric in IR_METRICS:
                mean_fields.append(fmt(mean(scores[system][metric])))
            f.write(f"{system},mean," + ",".join(mean_fields) + "\n")

    # Significance: for each metric, compare the best system against the second best
    # with a two-tailed paired t-test over the 10 queries (alpha = 0.05).
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "ir_significance.csv"), "w", newline="") as f:
        f.write("metric,best_system,best_mean,second_system,second_mean,t,p_value,significant\n")
        print("\nPart 1: best vs second-best system per metric (paired two-tailed t-test)")
        for metric in IR_METRICS:
            means = {}
            for system in systems:
                means[system] = mean(scores[system][metric])
            ranked = sorted(systems, key=lambda system: means[system], reverse=True)
            best = ranked[0]
            second = ranked[1]

            t, p = stats.ttest_rel(scores[best][metric], scores[second][metric])
            if p < 0.05:
                significant = "yes"
            else:
                significant = "no"

            f.write(f"{metric},{best},{fmt(means[best])},{second},{fmt(means[second])},"
                    f"{t:.3f},{p:.3f},{significant}\n")
            print(f"  {metric:12s} best=S{best} ({means[best]:.3f})  "
                  f"2nd=S{second} ({means[second]:.3f})  p={p:.3f}  significant={significant}")


# =============================================================================
# PART 2: TEXT ANALYSIS (MI, chi-squared, LDA)
# =============================================================================

# Each verse is one document. Preprocessing:
#   tokenise into runs of letters/digits, case-fold, remove the course stopword
#   list (englishST.txt). No stemming, so that the top-word tables stay readable.
# Tokens that appear in fewer than MIN_DOCS verses (over all three corpora) are
# ignored for the MI / chi-squared rankings.

CORPORA_FILE = os.path.join(DATA_DIR, "bible_and_quran.tsv")
STOPWORDS_FILE = os.path.join(DATA_DIR, "englishST.txt")
MIN_DOCS = 10
TOKEN_RE = re.compile(r"[^\W_]+")  # runs of letters/digits


def load_stopwords(path=STOPWORDS_FILE):
    stopwords = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            word = line.strip().lower()
            if word:
                stopwords.add(word)
    return stopwords


def preprocess(text, stopwords):
    tokens = []
    for token in TOKEN_RE.findall(text.lower()):
        if token not in stopwords:
            tokens.append(token)
    return tokens


def load_corpora(path=CORPORA_FILE):
    """Return parallel lists: corpus name of each verse, and its raw text."""
    names = []
    texts = []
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
    """MI def and a term with a zero count contributes 0.

    n11: target docs containing the term     n10: non-target docs containing the term
    n01: target docs without the term        n00: non-target docs without the term
    """
    n = n11 + n10 + n01 + n00
    n1_ = n11 + n10  # docs containing the term
    n0_ = n01 + n00  # docs not containing the term
    n_1 = n11 + n01  # target docs
    n_0 = n10 + n00  # non-target docs

    # The four terms of the MI sum: (cell count, its row total, its column total)
    terms = [
        (n11, n1_, n_1),
        (n01, n0_, n_1),
        (n10, n1_, n_0),
        (n00, n0_, n_0),
    ]
    total = 0.0
    for count, row_total, col_total in terms:
        if count > 0:  # a zero count contributes 0 (avoids log(0))
            total += (count / n) * math.log2(n * count / (row_total * col_total))
    return total


def chi_squared(n11, n10, n01, n00):
    """Chi-squared statistic for the 2x2 table (Lecture 15)."""
    n = n11 + n10 + n01 + n00
    numerator = n * (n11 * n00 - n10 * n01) ** 2
    denominator = (n11 + n01) * (n11 + n10) * (n10 + n00) * (n01 + n00)
    if denominator == 0:
        return 0.0
    return numerator / denominator


def token_scores(doc_tokens, names, target, min_docs=MIN_DOCS):
    """MI, chi2 and the four counts for every token, with target vs the other corpora."""
    n_target = names.count(target)       # verses in the target corpus
    n_other = len(names) - n_target      # verses in the other two corpora

    # document frequencies: in how many verses does each token appear?
    df_target = defaultdict(int)  # in the target corpus
    df_other = defaultdict(int)   # in the other corpora
    for tokens, corpus in zip(doc_tokens, names):
        for token in set(tokens):  # set(): count each verse at most once
            if corpus == target:
                df_target[token] += 1
            else:
                df_other[token] += 1

    all_tokens = set(df_target)
    all_tokens.update(df_other)

    rows = []
    for token in all_tokens:
        n11 = df_target[token]   # target verses containing the token
        n10 = df_other[token]    # other verses containing the token
        if n11 + n10 < min_docs:
            continue             # too rare: ignored
        n01 = n_target - n11     # target verses without the token
        n00 = n_other - n10      # other verses without the token
        rows.append({
            "token": token,
            "mi": mutual_information(n11, n10, n01, n00),
            "chi2": chi_squared(n11, n10, n01, n00),
            "n11": n11,
            "n10": n10,
            "n01": n01,
            "n00": n00,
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
        update_every = 0          # update once per pass over the whole corpus
        chunksize = len(bows)
    else:
        update_every = 1          # gensim's default: online updates
        chunksize = 2000          # after every chunk of 2,000 verses

    lda = LdaModel(
        corpus=bows,
        id2word=dictionary,
        num_topics=num_topics,
        random_state=seed,
        passes=passes,
        iterations=iterations,
        alpha="auto",
        eta="auto",
        update_every=update_every,
        chunksize=chunksize,
    )
    coherence_model = CoherenceModel(model=lda, texts=doc_tokens, dictionary=dictionary,
                                     coherence="c_v", processes=1)
    coherence = coherence_model.get_coherence()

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
        sums = [0.0] * num_topics
        n_verses = 0
        for d in range(len(names)):
            if names[d] == corpus:
                n_verses += 1
                for k in range(num_topics):
                    sums[k] += theta[d][k]
        averages[corpus] = []
        for k in range(num_topics):
            averages[corpus].append(sums[k] / n_verses)
    return lda, theta, averages, coherence


def top_indices(values, n):
    """Indices of the n largest values, largest first."""
    indices = list(range(len(values)))
    indices.sort(key=lambda i: values[i], reverse=True)
    return indices[:n]


def topic_words(lda, k, n):
    """The n most probable words of topic k, as one space-separated string."""
    words = []
    for word, probability in lda.show_topic(k, n):
        words.append(word)
    return " ".join(words)


def write_lda_summary(f, name, lda, averages, coherence):
    """One row per corpus: its top topic, that topic's average and top words."""
    print(f"  LDA {name} training: c_v coherence = {coherence:.3f}")
    for corpus in averages:
        k = top_indices(averages[corpus], 1)[0]
        words = topic_words(lda, k, 8)
        f.write(f"{name},{coherence:.3f},{corpus},{k},{averages[corpus][k]:.3f},{words}\n")


def write_corpus_statistics(path, names, texts, doc_tokens, stopwords):
    """Descriptive numbers quoted in the report's Token Analysis section."""
    corpora = sorted(set(names))
    lines = []

    lines.append(f"verses: {len(names)} in total")
    for corpus in corpora:
        share = 100 * names.count(corpus) / len(names)
        lines.append(f"  {corpus}: {names.count(corpus)} ({share:.1f}% of all verses)")
    lines.append(f"stopword list: {len(stopwords)} words")

    # mean verse length in whitespace-separated words (before preprocessing)
    for corpus in corpora:
        lengths = []
        for name, text in zip(names, texts):
            if name == corpus:
                lengths.append(len(text.split()))
        lines.append(f"mean verse length {corpus}: {mean(lengths):.1f} words")

    # how many token types the MIN_DOCS threshold removes
    verses_with = defaultdict(int)   # token -> number of verses that contain it
    for tokens in doc_tokens:
        for token in set(tokens):
            verses_with[token] += 1
    removed = 0
    for token in verses_with:
        if verses_with[token] < MIN_DOCS:
            removed += 1
    lines.append(f"token types: {len(verses_with)}; in fewer than {MIN_DOCS} verses: {removed}; "
                 f"kept: {len(verses_with) - removed}")

    # the most common token of each corpus, by verse rate
    for corpus in corpora:
        counts = defaultdict(int)
        n_verses = 0
        for name, tokens in zip(names, doc_tokens):
            if name == corpus:
                n_verses += 1
                for token in set(tokens):
                    counts[token] += 1
        top = max(counts, key=lambda token: counts[token])
        lines.append(f"most common token in {corpus}: {top} ({100 * counts[top] / n_verses:.1f}% of verses)")

    # translation features discussed in the report
    ot_lord = 0
    quran_muhammad = 0
    quran_muhammad_gloss = 0
    allah = 0
    gloss = {"Quran": 0, "Bible": 0}
    for name, text, tokens in zip(names, texts, doc_tokens):
        if name == "OT" and re.search(r"\bLORD\b", text):
            ot_lord += 1
        if name == "Quran":
            allah += len(re.findall(r"\bAllah\b", text))
            if "muhammad" in tokens:
                quran_muhammad += 1
                if "(Muhammad)" in text:
                    quran_muhammad_gloss += 1
        if "(" in text:   # a parenthetical gloss added by the translator
            gloss["Quran" if name == "Quran" else "Bible"] += 1
    n_quran = names.count("Quran")
    n_bible = len(names) - n_quran
    lines.append(f"OT verses containing 'LORD': {ot_lord}")
    lines.append(f"Quran verses containing the token muhammad: {quran_muhammad}, "
                 f"of which with '(Muhammad)': {quran_muhammad_gloss}")
    lines.append(f"verses with a parenthetical gloss: Quran {100 * gloss['Quran'] / n_quran:.1f}%, "
                 f"OT and NT {100 * gloss['Bible'] / n_bible:.1f}%")
    lines.append(f"occurrences of 'Allah' in the Quran: {allah}")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def run_part2():
    os.makedirs(OUT_DIR, exist_ok=True)
    stopwords = load_stopwords()
    names, texts = load_corpora()

    doc_tokens = []
    for text in texts:
        doc_tokens.append(preprocess(text, stopwords))

    corpora = sorted(set(names))
    print("\nPart 2: verses per corpus:")
    for corpus in corpora:
        print(f"  {corpus}: {names.count(corpus)}")
    write_corpus_statistics(os.path.join(OUT_DIR, "part2_corpus_statistics.txt"),
                            names, texts, doc_tokens, stopwords)

    # --- MI and chi-squared: one ranked list per corpus per method ---
    for target in corpora:
        rows = token_scores(doc_tokens, names, target)
        for method in ["mi", "chi2"]:
            # highest score first; ties broken alphabetically (sort by token first, then
            # by score: Python's sort is stable, so equal scores keep alphabetical order)
            ranked = sorted(rows, key=lambda row: row["token"])
            ranked = sorted(ranked, key=lambda row: row[method], reverse=True)

            with open(os.path.join(OUT_DIR, f"part2_{method}_{target}.csv"), "w") as f:
                f.write("token,score\n")
                for row in ranked:
                    f.write(f"{row['token']},{row[method]:.6f}\n")

            # top 10 with counts and rates, for the report tables
            with open(os.path.join(OUT_DIR, f"part2_{method}_{target}_top10.csv"), "w") as f:
                f.write("rank,token,score,n11,n10,n01,n00,rate_target,rate_other\n")
                for rank, row in enumerate(ranked[:10], start=1):
                    fields = [
                        str(rank),
                        row["token"],
                        f"{row[method]:.4f}",
                        str(row["n11"]),
                        str(row["n10"]),
                        str(row["n01"]),
                        str(row["n00"]),
                        f"{row['rate_target']:.4f}",
                        f"{row['rate_other']:.4f}",
                    ]
                    f.write(",".join(fields) + "\n")

            top10 = []
            for row in ranked[:10]:
                top10.append(row["token"])
            print(f"  {target} {method:4s}: " + ", ".join(top10))

    # --- LDA with 20 topics on all verses ---
    lda, theta, averages, coherence = run_lda(doc_tokens, names)

    # Train a second model with gensim's default online training (all other settings unchanged),
    # to justify using batch training
    online = run_lda(doc_tokens, names, batch=False)
    online_lda, online_theta, online_averages, online_coherence = online
    with open(os.path.join(OUT_DIR, "part2_lda_online_vs_batch.csv"), "w") as f:
        f.write("training,c_v,corpus,top_topic,average,top_words\n")
        write_lda_summary(f, "online", online_lda, online_averages, online_coherence)
        write_lda_summary(f, "batch", lda, averages, coherence)

    # Average probability of every topic in every corpus
    with open(os.path.join(OUT_DIR, "part2_lda_corpus_topic_averages.csv"), "w") as f:
        f.write("topic," + ",".join(corpora) + ",top_words\n")
        for k in range(lda.num_topics):
            fields = [str(k)]
            for corpus in corpora:
                fields.append(f"{averages[corpus][k]:.4f}")
            fields.append(topic_words(lda, k, 10))
            f.write(",".join(fields) + "\n")

    with open(os.path.join(OUT_DIR, "part2_lda_topics.txt"), "w") as f:
        # The 3 topics with the highest average in each corpus, with their top 10 words
        for corpus in corpora:
            top3 = top_indices(averages[corpus], 3)
            f.write(f"=== {corpus}: top 3 topics {top3} ===\n")
            for k in top3:
                f.write(f"Topic {k} (average probability {averages[corpus][k]:.4f})\n")
                for word, probability in lda.show_topic(k, 10):
                    f.write(f"  {word}\t{probability:.4f}\n")
            f.write("\n")

        # To help label the topics: for each topic, the 5 verses with the highest
        # probability overall, then the top 3 verses within each corpus
        f.write("=== Highest-probability verses per topic ===\n")
        for k in range(lda.num_topics):
            f.write(f"Topic {k}: {topic_words(lda, k, 10)}\n")
            probabilities = []
            for d in range(len(texts)):
                probabilities.append(theta[d][k])
            ranked = top_indices(probabilities, len(texts))  # all verses, best first

            chosen = ranked[:5]
            for corpus in corpora:
                added = 0
                for d in ranked:
                    if added == 3:
                        break
                    if names[d] == corpus and d not in chosen:
                        chosen.append(d)
                        added += 1

            for d in chosen:
                f.write(f"  [{names[d]} {theta[d][k]:.3f}] {texts[d][:200]}\n")

    for corpus in corpora:
        top = top_indices(averages[corpus], 1)[0]
        print(f"  LDA top topic for {corpus}: {top} ({averages[corpus][top]:.3f})")


# =============================================================================
# PART 3: SENTIMENT CLASSIFICATION
# =============================================================================

# Data: train.tsv (8,000 DynaSent sentences) is shuffled with SEED and split
# 80% train / 20% dev. Everything (vocabulary, IDF, hyperparameters, the choice
# of the improved system) is decided on these two splits only.

TRAIN_FILE = os.path.join(DATA_DIR, "train.tsv")
TEST_FILE = os.path.join(DATA_DIR, "test.tsv")
SEED = 0
DEV_FRACTION = 0.2
CLASSES = ["positive", "negative", "neutral"]   # order used in classification.csv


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
    dev = rows[:n_dev]
    train = rows[n_dev:]
    return train, dev


def safe_divide(a, b):
    """a / b = 0 when b is 0"""
    if b == 0:
        return 0.0
    return a / b


def per_class_scores(gold, pred):
    """Precision, recall, F1 for each class plus their macro-averages. 0/0 counts as 0.
    Returns {class: (precision, recall, f1), ..., "macro": (precision, recall, f1)}."""
    scores = {}
    for c in CLASSES:
        true_positives = 0
        n_predicted = 0   # sentences predicted as c
        n_gold = 0        # sentences whose gold label is c
        for g, p in zip(gold, pred):
            if p == c:
                n_predicted += 1
            if g == c:
                n_gold += 1
            if g == c and p == c:
                true_positives += 1
        precision = safe_divide(true_positives, n_predicted)
        recall = safe_divide(true_positives, n_gold)
        f1 = safe_divide(2 * precision * recall, precision + recall)
        scores[c] = (precision, recall, f1)

    # macro-average = unweighted mean over the three classes
    macro_p = mean([scores[c][0] for c in CLASSES])
    macro_r = mean([scores[c][1] for c in CLASSES])
    macro_f = mean([scores[c][2] for c in CLASSES])
    scores["macro"] = (macro_p, macro_r, macro_f)
    return scores


def scores_to_fields(scores):
    """The 12 numbers of one classification.csv row, in the required order."""
    fields = []
    for c in CLASSES + ["macro"]:
        precision, recall, f1 = scores[c]
        fields.append(fmt(precision))
        fields.append(fmt(recall))
        fields.append(fmt(f1))
    return fields


def macro_f1(gold, pred):
    return per_class_scores(gold, pred)["macro"][2]


# Baseline: punctuation stripped, lower-cased, whitespace split, raw word
# counts (BOW) with an OOV column, and a linear-kernel SVM with C=1000 (as in Lab 8).

PUNCTUATION_RE = re.compile(f"[{string.punctuation}]")


def baseline_tokenise(text):
    text = PUNCTUATION_RE.sub("", text)  # remove punctuation
    text = text.lower()
    return text.split()                  # split on whitespace


def build_vocab(token_lists):
    """word -> column id, built from the TRAINING split only. Last column = out-of-vocabulary."""
    vocab = set()
    for tokens in token_lists:
        vocab.update(tokens)

    word2id = {}
    for word in sorted(vocab):
        word2id[word] = len(word2id)
    word2id["<OOV>"] = len(word2id)
    return word2id


def bow_matrix(token_lists, word2id):
    """Sparse count matrix: one row per sentence, one column per vocabulary word (+ OOV)."""
    from scipy.sparse import dok_matrix
    X = dok_matrix((len(token_lists), len(word2id)))
    oov = word2id["<OOV>"]
    for i, tokens in enumerate(token_lists):
        for word in tokens:
            column = word2id.get(word, oov)  # unseen words go to the OOV column
            X[i, column] += 1
    return X.tocsr()


class BaselineSVM:
    def fit(self, texts, labels):
        from sklearn.svm import SVC
        tokens = [baseline_tokenise(t) for t in texts]
        self.word2id = build_vocab(tokens)
        X = bow_matrix(tokens, self.word2id)
        self.model = SVC(C=1000, kernel="linear", random_state=SEED)
        self.model.fit(X, labels)
        return self

    def predict(self, texts):
        tokens = [baseline_tokenise(t) for t in texts]
        X = bow_matrix(tokens, self.word2id)
        return list(self.model.predict(X))


# --- Classical improvements (intermediate steps, compared on dev) ---------------------

# tokenise_v2: lower-case, "n't" -> " not", keep "!" and "?" as tokens (the baseline
# deletes them, but "!!" carries sentiment), keep words with apostrophes together.

NEGATORS = {"not", "no", "never", "nothing", "nobody", "none", "nor", "cannot", "without"}

# a token is either a word (letters/digits, optionally with an apostrophe part such as
# "it's") or a single "!" or "?"
TOKEN_V2_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?]")


def tokenise_v2(text):
    text = text.lower()
    text = text.replace("’", "'")           # curly apostrophe -> straight
    text = re.sub(r"n't\b", " not", text)   # "didn't" -> "did not"
    return TOKEN_V2_RE.findall(text)


def tokenise_negation(text):
    """tokenise_v2, plus a NOT_ prefix on the (up to) 3 words after a negator,
    so that "not happy" and "happy" become different features."""
    out = []
    words_left_to_mark = 0
    for token in tokenise_v2(text):
        if token in NEGATORS:
            out.append(token)
            words_left_to_mark = 3
        elif token in "!?":
            out.append(token)
            words_left_to_mark = 0      # punctuation ends the negation
        elif words_left_to_mark > 0:
            out.append("NOT_" + token)
            words_left_to_mark -= 1
        else:
            out.append(token)
    return out


class SklearnTextClassifier:
    """A vectoriser (vocabulary/IDF fitted on the training split) + a linear classifier."""

    def __init__(self, vectorizer, classifier):
        self.vectorizer = vectorizer
        self.classifier = classifier

    def fit(self, texts, labels):
        X = self.vectorizer.fit_transform(texts)   # learns vocabulary/IDF from training texts
        self.classifier.fit(X, labels)
        return self

    def predict(self, texts):
        X = self.vectorizer.transform(texts)
        return list(self.classifier.predict(X))


# Feature selection by MI (system F): keep only the MI_TOP_N features with the highest
# MI on the training split, using our own mutual_information() from Part 2.
# MI_TOP_N was chosen on dev from 1k, 5k, 10k, 20k and 40k.
MI_TOP_N = 40000


def mi_feature_scores(X, labels):
    """MI of every feature (column of X), computed on the training split.

    For each class, a feature's 2x2 table counts the training sentences that do / do not
    contain it, in that class vs. the other two classes (as in Part 2). A feature's score
    is its highest MI over the three classes.
    """
    import numpy as np
    present = (X > 0).astype(int).tocsc()                       # 1 if the sentence contains the feature
    sentences_with_feature = np.asarray(present.sum(axis=0)).ravel()
    n_sentences = len(labels)
    n_features = X.shape[1]

    scores = [0.0] * n_features
    for c in CLASSES:
        in_class = np.array([1 if label == c else 0 for label in labels])
        n_class = int(in_class.sum())
        class_sentences_with_feature = present.T @ in_class     # N11 for every feature
        for j in range(n_features):
            n11 = int(class_sentences_with_feature[j])
            n10 = int(sentences_with_feature[j]) - n11
            n01 = n_class - n11
            n00 = n_sentences - n_class - n10
            mi = mutual_information(n11, n10, n01, n00)
            if mi > scores[j]:
                scores[j] = mi
    return scores


class MISelectedClassifier:
    """Like SklearnTextClassifier, but the classifier only sees the n_features features
    with the highest MI on the training split."""

    def __init__(self, vectorizer, classifier, n_features):
        self.vectorizer = vectorizer
        self.classifier = classifier
        self.n_features = n_features

    def fit(self, texts, labels):
        X = self.vectorizer.fit_transform(texts)
        scores = mi_feature_scores(X, labels)
        ranked = sorted(range(len(scores)), key=lambda j: scores[j], reverse=True)
        self.keep = sorted(ranked[:self.n_features])   # column ids of the selected features
        self.classifier.fit(X[:, self.keep], labels)
        return self

    def predict(self, texts):
        X = self.vectorizer.transform(texts)
        return list(self.classifier.predict(X[:, self.keep]))


def classical_systems():
    """The classical systems compared on dev"""
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC

    def counts():
        """Same word counts as the baseline."""
        return CountVectorizer(tokenizer=baseline_tokenise, lowercase=False, token_pattern=None)

    def tfidf(tokeniser):
        """tf-idf of unigrams and bigrams."""
        return TfidfVectorizer(tokenizer=tokeniser, lowercase=False, token_pattern=None,
                               ngram_range=(1, 2), sublinear_tf=True)

    systems = {}
    systems["A: BOW counts + LinearSVC C=0.1"] = SklearnTextClassifier(
        counts(),
        LinearSVC(C=0.1, random_state=SEED),
    )
    systems["B: BOW counts + LogReg C=1"] = SklearnTextClassifier(
        counts(),
        LogisticRegression(C=1, max_iter=2000),
    )
    systems["C: new tokeniser + tf-idf 1-2 grams + LogReg C=10"] = SklearnTextClassifier(
        tfidf(tokenise_v2),
        LogisticRegression(C=10, max_iter=2000),
    )
    systems["D: C + balanced class weights"] = SklearnTextClassifier(
        tfidf(tokenise_v2),
        LogisticRegression(C=10, max_iter=2000, class_weight="balanced"),
    )
    systems["E: D + negation marking"] = SklearnTextClassifier(
        tfidf(tokenise_negation),
        LogisticRegression(C=10, max_iter=2000, class_weight="balanced"),
    )
    systems[f"F: D + only the top {MI_TOP_N // 1000}k features by MI"] = MISelectedClassifier(
        tfidf(tokenise_v2),
        LogisticRegression(C=10, max_iter=2000, class_weight="balanced"),
        n_features=MI_TOP_N,
    )
    return systems


# --- Improved system: fine-tuned RoBERTa ----------------------------------------------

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
    """The Apple GPU (MPS) if available, otherwise the CPU."""
    import torch
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def finetune_roberta(train_texts, train_labels, dev_texts=None, dev_labels=None):
    """Fine-tune roberta-base for 3 epochs; print dev macro-F1 after each epoch."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    set_torch_seeds()
    device = torch_device()

    # label <-> number mappings, e.g. "positive" <-> 0
    label2id = {}
    id2label = {}
    for i, label in enumerate(CLASSES):
        label2id[label] = i
        id2label[i] = label

    tokenizer = AutoTokenizer.from_pretrained(ROBERTA_CHECKPOINT, revision=ROBERTA_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        ROBERTA_CHECKPOINT,
        revision=ROBERTA_REVISION,
        num_labels=len(CLASSES),
        label2id=label2id,
        id2label=id2label,
    )
    model.to(device)

    # Turn the training sentences into token ids, padded/truncated to MAX_LENGTH
    encoded = tokenizer(train_texts, padding="max_length", truncation=True,
                        max_length=MAX_LENGTH, return_tensors="pt")
    targets = torch.tensor([label2id[label] for label in train_labels])
    dataset = TensorDataset(encoded["input_ids"], encoded["attention_mask"], targets)
    shuffle_generator = torch.Generator().manual_seed(SEED)  # fixed batch order
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=shuffle_generator)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = EPOCHS * len(loader)
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    with open(os.path.join(OUT_DIR, "part3_roberta_epochs.csv"), "w") as f:
        f.write("epoch,dev_macro_f1\n")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for input_ids, attention_mask, labels in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            output.loss.backward()
            optimizer.step()
            scheduler.step()

        if dev_texts is not None:  # dev scores are only reported, never used for training
            dev_predictions = predict_roberta(model, tokenizer, dev_texts)
            dev_f1 = macro_f1(dev_labels, dev_predictions)
            print(f"  RoBERTa epoch {epoch}: dev macro-F1 = {dev_f1:.3f}")
            with open(os.path.join(OUT_DIR, "part3_roberta_epochs.csv"), "a") as f:
                f.write(f"{epoch},{fmt(dev_f1)}\n")
    return model, tokenizer


def predict_roberta(model, tokenizer, texts):
    import torch
    device = next(model.parameters()).device
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch_texts = texts[start:start + BATCH_SIZE]
            batch = tokenizer(batch_texts, padding=True, truncation=True,
                              max_length=MAX_LENGTH, return_tensors="pt")
            batch = batch.to(device)
            logits = model(**batch).logits          # one score per class
            best_ids = logits.argmax(dim=1).tolist()  # highest-scoring class per sentence
            for class_id in best_ids:
                predictions.append(model.config.id2label[class_id])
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
    counts = {}
    for g in CLASSES:
        counts[g] = {}
        for p in CLASSES:
            counts[g][p] = 0
    for g, p in zip(gold, pred):
        counts[g][p] += 1
    return counts


def write_confusion(f, name, gold, pred):
    counts = confusion_matrix(gold, pred)
    f.write(f"{name} (rows = gold, columns = predicted)\n")
    f.write("gold\\pred," + ",".join(CLASSES) + "\n")
    for g in CLASSES:
        fields = [g]
        for p in CLASSES:
            fields.append(str(counts[g][p]))
        f.write(",".join(fields) + "\n")
    f.write("\n")


# The three baseline dev errors discussed in the report.
ERROR_EXAMPLES = ["s901352", "s757037", "s599608"]


def run_part3():
    os.makedirs(OUT_DIR, exist_ok=True)
    train, dev = split_train_dev(load_tsv(TRAIN_FILE))
    test = load_tsv(TEST_FILE)
    splits = {"train": train, "dev": dev, "test": test}

    # texts[split] and gold[split]: the sentences and their gold labels
    texts = {}
    gold = {}
    for split, rows in splits.items():
        texts[split] = [row[1] for row in rows]
        gold[split] = [row[2] for row in rows]

    print(f"\nPart 3: {len(train)} train / {len(dev)} dev / {len(test)} test sentences")

    # 1) Baseline and improved system, both trained on the training split only.
    baseline = BaselineSVM().fit(texts["train"], gold["train"])
    improved = RobertaClassifier().fit(texts["train"], gold["train"], texts["dev"], gold["dev"])
    systems = {"baseline": baseline, "improved": improved}

    # predictions[(system, split)] = list of predicted labels
    predictions = {}
    for system_name, system in systems.items():
        for split in texts:
            predictions[(system_name, split)] = system.predict(texts[split])

    # 2) classification.csv in the required format
    with open("classification.csv", "w", newline="") as f:
        f.write("system,split,p-pos,r-pos,f-pos,p-neg,r-neg,f-neg,p-neu,r-neu,f-neu,"
                "p-macro,r-macro,f-macro\n")
        for system_name in systems:
            for split in ["train", "dev", "test"]:
                scores = per_class_scores(gold[split], predictions[(system_name, split)])
                fields = scores_to_fields(scores)
                f.write(f"{system_name},{split}," + ",".join(fields) + "\n")

    for system_name in systems:
        for split in texts:
            score = macro_f1(gold[split], predictions[(system_name, split)])
            print(f"  {system_name:8s} {split:5s} macro-F1 = {score:.3f}")

    # 3) Dev comparison of all systems tried (same 1,600 dev sentences for every system)
    with open(os.path.join(OUT_DIR, "part3_dev_comparison.csv"), "w") as f:
        f.write("system,train_macro_f1,dev_macro_f1,dev_f_pos,dev_f_neg,dev_f_neu\n")

        def write_row(name, train_pred, dev_pred):
            train_scores = per_class_scores(gold["train"], train_pred)
            dev_scores = per_class_scores(gold["dev"], dev_pred)
            fields = [name, fmt(train_scores["macro"][2]), fmt(dev_scores["macro"][2])]
            for c in CLASSES:
                fields.append(fmt(dev_scores[c][2]))  # per-class dev F1
            f.write(",".join(fields) + "\n")
            print(f"  {name:55s} dev macro-F1 = {dev_scores['macro'][2]:.3f}")

        write_row("Baseline: BOW counts + linear SVM C=1000",
                  predictions[("baseline", "train")], predictions[("baseline", "dev")])
        for name, model in classical_systems().items():
            model.fit(texts["train"], gold["train"])
            write_row(name, model.predict(texts["train"]), model.predict(texts["dev"]))
        write_row("Improved: fine-tuned roberta-base",
                  predictions[("improved", "train")], predictions[("improved", "dev")])

    # 4) Error analysis material: confusion matrices and all baseline dev errors
    with open(os.path.join(OUT_DIR, "part3_confusion.csv"), "w") as f:
        for system_name in systems:
            for split in texts:
                if split != "train":
                    write_confusion(f, f"{system_name} {split}", gold[split],
                                    predictions[(system_name, split)])

    baseline_dev = predictions[("baseline", "dev")]
    improved_dev = predictions[("improved", "dev")]
    with open(os.path.join(OUT_DIR, "part3_baseline_dev_errors.tsv"), "w") as f:
        f.write("id\tgold\tbaseline\timproved\ttext\n")
        for i, (sentence_id, text, label) in enumerate(dev):
            if baseline_dev[i] != label:
                f.write(f"{sentence_id}\t{label}\t{baseline_dev[i]}\t{improved_dev[i]}\t{text}\n")

    print("  Error examples (id, gold, baseline, improved):")
    for i, (sentence_id, text, label) in enumerate(dev):
        if sentence_id in ERROR_EXAMPLES:
            print(f"    {sentence_id} {label} {baseline_dev[i]} {improved_dev[i]}: {text}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    if len(sys.argv) > 1:
        parts = sys.argv[1:]
    else:
        parts = ["1", "2", "3"]
    if "1" in parts:
        run_part1()
    if "2" in parts:
        run_part2()
    if "3" in parts:
        run_part3()
