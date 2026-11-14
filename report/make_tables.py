"""Turn the files written by code.py into LaTeX tables for the report (helper, not submitted)."""
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
TAB = os.path.join(ROOT, "report", "tables")
os.makedirs(TAB, exist_ok=True)
CORPORA = ["NT", "OT", "Quran"]


def write(name, text):
    with open(os.path.join(TAB, name), "w") as f:
        f.write(text)


# --- Part 1: best vs second-best per metric
rows = list(csv.DictReader(open(os.path.join(OUT, "ir_significance.csv"))))
lines = [r"\begin{tabular}{lccccc}", r"\toprule",
         r"Metric & Best (mean) & 2nd best (mean) & $t$ & $p$ & Significant? \\", r"\midrule"]
for r in rows:
    lines.append(f"{r['metric']} & S{r['best_system']} ({r['best_mean']}) & S{r['second_system']} "
                 f"({r['second_mean']}) & {r['t']} & {r['p_value']} & {r['significant']} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("ir.tex", "\n".join(lines) + "\n")

# --- Part 1: mean of every system (for context)
rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "ir_eval.csv"))) if r["query_number"] == "mean"]
metrics = ["P@10", "R@50", "r-precision", "AP", "nDCG@10", "nDCG@20"]
lines = [r"\begin{tabular}{l" + "c" * 6 + "}", r"\toprule",
         "System & " + " & ".join(metrics) + r" \\", r"\midrule"]
for r in rows:
    best = {m: max(float(x[m]) for x in rows) for m in metrics}
    cells = [(r"\textbf{%s}" % r[m]) if float(r[m]) == best[m] else r[m] for m in metrics]
    lines.append(f"S{r['system_number']} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("ir_means.tex", "\n".join(lines) + "\n")

# --- Part 2: top-10 tokens per corpus per method, with verse rates (% of verses)
for corpus in CORPORA:
    mi = list(csv.DictReader(open(os.path.join(OUT, f"part2_mi_{corpus}_top10.csv"))))
    chi = list(csv.DictReader(open(os.path.join(OUT, f"part2_chi2_{corpus}_top10.csv"))))
    lines = [r"\begin{tabular}{rlrrr@{\hskip 10pt}lrrr}", r"\toprule",
             r" & \multicolumn{4}{c}{MI} & \multicolumn{4}{c}{$\chi^2$} \\",
             r"\# & token & score & tgt\% & oth\% & token & score & tgt\% & oth\% \\", r"\midrule"]
    for a, b in zip(mi, chi):
        def cells(r, digits):
            arrow = "" if float(r["rate_target"]) > float(r["rate_other"]) else r"$\downarrow$"
            return (f"{r['token']}{arrow} & {float(r['score']):.{digits}f} & "
                    f"{100 * float(r['rate_target']):.1f} & {100 * float(r['rate_other']):.1f}")
        lines.append(f"{a['rank']} & {cells(a, 4)} & {cells(b, 0)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(f"tokens_{corpus}.tex", "\n".join(lines) + "\n")

# --- Part 2: all 20 topic averages
rows = list(csv.DictReader(open(os.path.join(OUT, "part2_lda_corpus_topic_averages.csv"))))
lines = [r"\begin{tabular}{rccc l}", r"\toprule",
         r"Topic & NT & OT & Quran & top words \\", r"\midrule"]
for r in rows:
    vals = [float(r[c]) for c in CORPORA]
    cells = [(r"\textbf{%.3f}" % v) if v == max(vals) and v > 1.5 * sorted(vals)[1] else "%.3f" % v
             for v in vals]
    words = " ".join(r["top_words"].split()[:7])
    lines.append(f"{r['topic']} & " + " & ".join(cells) + f" & {words} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("topic_averages.tex", "\n".join(lines) + "\n")

# --- Part 2: top-10 tokens with probabilities for each corpus's top-3 topics
topics = {}   # corpus -> [(topic id, avg, [(word, prob)])]
corpus = None
for line in open(os.path.join(OUT, "part2_lda_topics.txt")):
    if line.startswith("=== Highest"):
        break
    if line.startswith("==="):
        corpus = line.split()[1].rstrip(":")
        topics[corpus] = []
    elif line.startswith("Topic"):
        k = int(line.split()[1])
        avg = float(line.split("probability")[1].strip(" )\n"))
        topics[corpus].append((k, avg, []))
    elif line.startswith("  ") and corpus:
        w, p = line.split()
        topics[corpus][-1][2].append((w, float(p)))
LABELS = {9: "Christ \\& salvation", 6: "Law, heart \\& word", 12: "Measures \\& trees",
          2: "Kings \\& war", 11: "God's hand \\& judgement", 3: "Exodus \\& the land",
          7: "Revelation \\& the Book", 10: "Creation vs.\\ idols", 4: "Believers \\& hellfire"}
lines = [r"\begin{tabular}{llp{13.2cm}}", r"\toprule",
         r"Corpus & Topic (avg.) & Label: top-10 tokens with probabilities \\", r"\midrule"]
for corpus in CORPORA:
    for i, (k, avg, words) in enumerate(topics[corpus]):
        name = corpus if i == 0 else ""
        tokens = ", ".join(f"{w} {p:.3f}" for w, p in words)
        lines.append(f"{name} & T{k} ({avg:.3f}) & \\textbf{{{LABELS.get(k, '?')}}}: {tokens} \\\\")
    lines.append(r"\midrule" if corpus != CORPORA[-1] else r"\bottomrule")
lines.append(r"\end{tabular}")
write("topics.tex", "\n".join(lines) + "\n")

# --- Part 3: classification.csv and the dev comparison
path = os.path.join(ROOT, "classification.csv")
if os.path.exists(path):
    rows = list(csv.DictReader(open(path)))
    lines = [r"\begin{tabular}{ll" + "c" * 12 + "}", r"\toprule",
             r" & & \multicolumn{3}{c}{positive} & \multicolumn{3}{c}{negative} & "
             r"\multicolumn{3}{c}{neutral} & \multicolumn{3}{c}{macro} \\",
             r"System & Split & P & R & F & P & R & F & P & R & F & P & R & F \\", r"\midrule"]
    for r in rows:
        keys = [f"{m}-{c}" for c in ["pos", "neg", "neu", "macro"] for m in "prf"]
        lines.append(f"{r['system']} & {r['split']} & " + " & ".join(r[k] for k in keys) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("classification.tex", "\n".join(lines) + "\n")
path = os.path.join(OUT, "part3_dev_comparison.csv")
if os.path.exists(path):
    rows = list(csv.DictReader(open(path)))
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"System & Train F1 & Dev F1 & F-pos & F-neg & F-neu \\", r"\midrule"]
    for r in rows:
        lines.append(f"{r['system']} & {r['train_macro_f1']} & {r['dev_macro_f1']} & {r['dev_f_pos']} & "
                     f"{r['dev_f_neg']} & {r['dev_f_neu']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("dev_comparison.tex", "\n".join(lines) + "\n")
print("tables written to", TAB)
