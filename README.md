# Retrieval Evaluation & Sentiment Analysis

A Python toolkit for evaluating search rankings, comparing topic models and classifying sentiment. On a held-out sample of 1,500 DynaSent sentences, a fine-tuned RoBERTa model reached **0.727 macro-F1**, up from **0.472** for a bag-of-words SVM.

## Recalculate the scores

```sh
python demo.py
python -m unittest -v
```

Both commands use the Python standard library. The demo reconstructs class counts from the [test confusion matrices](confusion.csv) and evaluates a synthetic ranking. Rows are gold labels, columns are predicted labels. Macro-F1 gives positive, negative and neutral examples equal weight at the class level.

| Test F1 | Linear SVM | RoBERTa |
| --- | ---: | ---: |
| Positive | 0.473 | 0.722 |
| Negative | 0.345 | 0.650 |
| Neutral | 0.598 | 0.808 |

Negative sentiment was the hardest class for both models and saw the largest gain. The models used the same 6,400 training and 1,600 development sentences. Model selection used the development set, with a single final evaluation on the test set.

## Inside the [pipeline](pipeline.py)

1. **Retrieval** compares six systems over ten queries using precision, recall, R-precision, average precision, nDCG and paired significance tests. The DCG implementation uses linear gains and discounts ranks from two onward by log₂(rank).
2. **Corpus analysis** ranks tokens by mutual information and chi-squared association and compares online and batch LDA.
3. **Sentiment** compares sparse classifiers and a fine-tuned RoBERTa model, including per-class errors and confusion matrices.

## Running with your own data

Use Python 3.12 and install the optional dependencies with `python -m pip install -r requirements.txt`. Run `python pipeline.py 1`, `2` or `3` for an individual stage. The module header lists the filenames under `data/`. The original data, including the [DynaSent](https://github.com/cgpotts/dynasent) sentences, is excluded. The sentiment stage expects tab-separated files with id, text and sentiment columns and downloads pretrained weights on first use. Use a fresh model directory when changing splits.

Individual project by Aryandeep Singh Gill at the University of Edinburgh.
