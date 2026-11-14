"""Scratch: LDA convergence settings vs corpus separation and coherence (not submitted)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import code as cw  # noqa
from gensim.corpora import Dictionary
from gensim.models import LdaModel, CoherenceModel

names, texts = cw.load_corpora()
sw = cw.load_stopwords()
docs = [cw.preprocess(t, sw) for t in texts]
d = Dictionary(docs); d.filter_extremes(no_below=10, no_above=1.0, keep_n=None)
bows = [d.doc2bow(x) for x in docs]
corp = sorted(set(names))
configs = [
    dict(passes=30, iterations=200, alpha="symmetric", eta=None, chunksize=2000, update_every=1),
    dict(passes=30, iterations=400, alpha="symmetric", eta=None, chunksize=len(bows), update_every=0),
    dict(passes=30, iterations=400, alpha="auto", eta="auto", chunksize=len(bows), update_every=0),
    dict(passes=50, iterations=400, alpha=0.1, eta=0.01, chunksize=2000, update_every=1),
]
for cfg in configs:
    t0 = time.time()
    lda = LdaModel(bows, id2word=d, num_topics=20, random_state=0, **cfg)
    cv = CoherenceModel(model=lda, texts=docs, dictionary=d, coherence="c_v", processes=1).get_coherence()
    avg = {c: [0.0]*20 for c in corp}; cnt = {c: 0 for c in corp}
    for bow, c in zip(bows, names):
        cnt[c] += 1
        for k, p in lda.get_document_topics(bow, minimum_probability=0): avg[c][k] += p
    for c in corp: avg[c] = [x/cnt[c] for x in avg[c]]
    print(cfg, "c_v=%.3f time=%.0fs" % (cv, time.time()-t0), flush=True)
    for k in range(20):
        print("  %2d" % k, " ".join("%.3f" % avg[c][k] for c in corp), " ".join(w for w, _ in lda.show_topic(k, 8)))
    print("  top:", {c: sorted(range(20), key=lambda k: -avg[c][k])[:3] for c in corp}, flush=True)
