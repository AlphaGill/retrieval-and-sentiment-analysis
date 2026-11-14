"""Scratch: compare LDA settings by c_v coherence and eyeballing topics (not submitted)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import code as cw  # noqa
from gensim.corpora import Dictionary
from gensim.models import LdaModel, CoherenceModel

names, texts = cw.load_corpora()
sw = cw.load_stopwords()
docs = [cw.preprocess(t, sw) for t in texts]
configs = [
    dict(no_above=1.0, passes=10, alpha="symmetric", iterations=50),
    dict(no_above=1.0, passes=30, alpha="symmetric", iterations=200),
    dict(no_above=1.0, passes=30, alpha="auto", iterations=200),
    dict(no_above=0.1, passes=30, alpha="auto", iterations=200),
]
for cfg in configs:
    d = Dictionary(docs); d.filter_extremes(no_below=10, no_above=cfg["no_above"], keep_n=None)
    bows = [d.doc2bow(x) for x in docs]
    lda = LdaModel(bows, id2word=d, num_topics=20, random_state=0, passes=cfg["passes"],
                   iterations=cfg["iterations"], alpha=cfg["alpha"], eta="auto" if cfg["alpha"]=="auto" else None)
    cv = CoherenceModel(model=lda, texts=docs, dictionary=d, coherence="c_v", processes=1).get_coherence()
    print(cfg, "c_v=%.3f" % cv, flush=True)
    for k in range(20):
        print("  ", k, " ".join(w for w, _ in lda.show_topic(k, 8)))
