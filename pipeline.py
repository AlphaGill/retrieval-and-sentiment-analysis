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
# MAIN
# =============================================================================

if __name__ == "__main__":
    parts = sys.argv[1:] or ["1", "2", "3"]
    if "1" in parts:
        run_part1()
