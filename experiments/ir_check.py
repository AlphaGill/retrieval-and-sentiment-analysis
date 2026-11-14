"""Independent Part 1 audit; never writes the submitted results.

Run from any directory with .venv/bin/python experiments/ir_check.py.
Metrics follow the definitions supplied in the review brief (Lecture 9).
"""

import csv
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ['P@10', 'R@50', 'r-precision', 'AP', 'nDCG@10', 'nDCG@20']
HEADER = ['system_number', 'query_number', *METRICS]
SYSTEMS = range(1, 7)
QUERIES = range(1, 11)


def load_inputs():
    judgments = defaultdict(dict)
    runs = defaultdict(list)
    issues = []
    with (ROOT / 'data/qrels.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            query, doc = int(row['query_id']), int(row['doc_id'])
            if doc in judgments[query]:
                issues.append(f'Duplicate qrel: query {query}, document {doc}')
            judgments[query][doc] = int(row['relevance'])
    with (ROOT / 'data/systemresults.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = int(row['system_number']), int(row['query_number'])
            runs[key].append((int(row['rank_of_doc']), int(row['doc_number'])))
    expected = {(system, query) for system in SYSTEMS for query in QUERIES}
    for key in sorted(set(runs) - expected):
        issues.append(f'Unexpected system/query: {key}')
    for key in sorted(expected):
        ranked = sorted(runs[key], key=lambda item: item[0])
        ranks = [rank for rank, _ in ranked]
        docs = [doc for _, doc in ranked]
        if ranks != list(range(1, 501)):
            issues.append(f'{key}: ranks are not exactly 1 through 500')
        if len(set(docs)) != len(docs):
            issues.append(f'{key}: duplicate retrieved documents')
        if key[1] not in judgments:
            issues.append(f'{key}: missing qrels query')
        runs[key] = docs
    return judgments, runs, issues


def dcg(grades):
    return math.fsum(grade if rank == 1 else grade / math.log2(rank)
                     for rank, grade in enumerate(grades, start=1))


def evaluate(docs, judgments):
    # Membership alone determines binary relevance, including a grade of zero.
    relevant = [doc in judgments for doc in docs]
    total = len(judgments)
    p10 = sum(relevant[:10]) / 10
    r50 = sum(relevant[:50]) / total if total else 0.0
    rprecision = sum(relevant[:total]) / total if total else 0.0
    hits = 0
    precisions = []
    for rank, is_relevant in enumerate(relevant, start=1):
        if is_relevant:
            hits += 1
            precisions.append(hits / rank)
    ap = math.fsum(precisions) / total if total else 0.0
    ideal = sorted(judgments.values(), reverse=True)
    ndcg = []
    for cutoff in (10, 20):
        denominator = dcg(ideal[:cutoff])
        numerator = dcg([judgments.get(doc, 0) for doc in docs[:cutoff]])
        ndcg.append(numerator / denominator if denominator else 0.0)
    return [p10, r50, rprecision, ap, *ndcg]


def expected_results(judgments, runs):
    results = {}
    for system in SYSTEMS:
        for query in QUERIES:
            results[(system, str(query))] = evaluate(runs[(system, query)],
                                                      judgments.get(query, {}))
        # Average full-precision scores; round only when comparing CSV fields.
        results[(system, 'mean')] = [
            math.fsum(results[(system, str(query))][i] for query in QUERIES) / 10
            for i in range(len(METRICS))
        ]
    return results


def audit_submission(expected):
    raw = (ROOT / 'ir_eval.csv').read_bytes()
    lines = raw.decode('utf-8').splitlines()
    issues = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            issues.append(f'ir_eval.csv line {number}: blank line')
        if line != line.rstrip():
            issues.append(f'ir_eval.csv line {number}: trailing whitespace')
    rows = list(csv.reader(lines))
    if not rows or rows[0] != HEADER or lines[0] != ','.join(HEADER):
        issues.append('ir_eval.csv: incorrect header')
    keys = [(str(system), str(query)) for system, query in expected]
    actual_keys = [(row[0], row[1]) for row in rows[1:] if len(row) >= 2]
    if actual_keys != keys:
        issues.append('ir_eval.csv: wrong row order, missing rows, or extra rows')
    seen = set()
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(HEADER):
            issues.append(f'ir_eval.csv line {number}: expected 8 fields, got {len(row)}')
            continue
        try:
            key = int(row[0]), row[1]
        except ValueError:
            issues.append(f'ir_eval.csv line {number}: invalid system number')
            continue
        if key in seen:
            issues.append(f'ir_eval.csv line {number}: duplicate row {key}')
        seen.add(key)
        if key not in expected:
            issues.append(f'ir_eval.csv line {number}: unexpected row {key}')
            continue
        for metric, field, value in zip(METRICS, row[2:], expected[key]):
            if not re.fullmatch(r'\d+\.\d{3}', field):
                issues.append(f'{key} {metric}: invalid 3-decimal field {field!r}')
            wanted = f'{value:.3f}'
            if field != wanted:
                issues.append(f'{key} {metric}: CSV {field!r}, independent {wanted}')
    for key in expected.keys() - seen:
        issues.append(f'ir_eval.csv: missing row {key}')
    return issues


def audit_significance(expected):
    from scipy.stats import ttest_rel

    header = ['metric', 'best_system', 'best_mean', 'second_system',
              'second_mean', 't', 'p_value', 'significant']
    with (ROOT / 'outputs/ir_significance.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        issues = [] if reader.fieldnames == header else ['Incorrect significance header']
    if [row.get('metric') for row in rows] != METRICS:
        issues.append('Incorrect significance metric rows or order')
    by_metric = {row.get('metric'): row for row in rows}
    mean_ties = []
    for index, metric in enumerate(METRICS):
        means = {system: expected[(system, 'mean')][index] for system in SYSTEMS}
        ranking = sorted(SYSTEMS, key=lambda system: means[system], reverse=True)
        for offset, first in enumerate(SYSTEMS):
            for second in list(SYSTEMS)[offset + 1:]:
                if math.isclose(means[first], means[second], rel_tol=0, abs_tol=1e-12):
                    mean_ties.append(f'{metric}: S{first} / S{second}')
        best, second = ranking[:2]
        best_scores = [expected[(best, str(query))][index] for query in QUERIES]
        second_scores = [expected[(second, str(query))][index] for query in QUERIES]
        test = ttest_rel(best_scores, second_scores, alternative='two-sided')
        wanted = [metric, str(best), f'{means[best]:.3f}', str(second),
                  f'{means[second]:.3f}', f'{test.statistic:.3f}',
                  f'{test.pvalue:.3f}', 'yes' if test.pvalue < 0.05 else 'no']
        row = by_metric.get(metric, {})
        for field, value in zip(header, wanted):
            if row.get(field) != value:
                issues.append(f'Significance {metric} {field}: '
                              f'CSV {row.get(field)!r}, independent {value!r}')
    return issues, mean_ties


def main():
    judgments, runs, input_issues = load_inputs()
    expected = expected_results(judgments, runs)
    significance_issues, mean_ties = audit_significance(expected)
    issues = input_issues + audit_submission(expected) + significance_issues
    print('Independent audit: 60 query rows, 6 mean rows, 396 metric values.')
    print('Input/CSV/significance issues:', len(issues))
    for issue in issues:
        print(' -', issue)
    print('System mean ties:', '; '.join(mean_ties) if mean_ties else 'none')
    print('Full-precision system means:')
    for system in SYSTEMS:
        print(system, ' '.join(f'{value:.12f}' for value in expected[(system, 'mean')]))
    return bool(issues)


if __name__ == '__main__':
    raise SystemExit(main())
