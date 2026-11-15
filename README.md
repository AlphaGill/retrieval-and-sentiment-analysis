# TTDS Coursework 2

Submission files (repo root): `ir_eval.csv`, `classification.csv`, `code.py`, `report/Report.pdf`.

## Setup
```bash
/opt/miniconda3/bin/conda create -y -p .venv python=3.12
.venv/bin/pip install numpy scipy scikit-learn gensim pandas torch transformers accelerate
```

## Run
```bash
.venv/bin/python code.py        # all parts (Part 3 fine-tunes RoBERTa once, ~10 min, cached in models/)
.venv/bin/python code.py 1      # only Part 1 (also 2, 3)
.venv/bin/python checkers/check_ir_format.py ir_eval.csv
.venv/bin/python checkers/check_classification_format.py classification.csv
```
Inputs live in `data/`: `systemresults.csv`, `qrels.csv`, `bible_and_quran.tsv`, `englishST.txt`, `train.tsv`
(and `test.tsv` once released).

## Report
```bash
.venv/bin/python report/make_tables.py            # tables from outputs/ -> report/tables/
cd report && ~/Library/TinyTeX/bin/universal-darwin/pdflatex Report.tex
```

## When the test set is released (Mon 23 Nov)
1. Save it as `data/test.tsv` (same columns: id, text, sentiment).
2. `.venv/bin/python code.py 3` — re-uses the saved fine-tuned model in `models/roberta_sentiment`
   (both systems are unchanged; the baseline is retrained on the same training split with the same seed).
3. Check `classification.csv` with the checker, regenerate tables, replace `TESTPLACEHOLDER` in
   `report/sections/classification.tex` with the test discussion, recompile.

![icon](assets/icon.svg)
