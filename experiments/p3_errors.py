import sys, os, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import code as cw
from collections import Counter
rows = cw.load_tsv(cw.TRAIN_FILE)
tr, dv = cw.split_train_dev(rows)
m = cw.BaselineSVM().fit([r[1] for r in tr], [r[2] for r in tr])
pred = m.predict([r[1] for r in dv])
print(Counter((r[2], p) for r, p in zip(dv, pred)))
errs = [(r, p) for r, p in zip(dv, pred) if r[2] != p]
random.Random(1).shuffle(errs)
for (i, t, g), p in errs[:45]:
    oov = [w for w in cw.baseline_tokenise(t) if w not in m.word2id]
    print(f"{i}\tgold={g}\tpred={p}\t{t}\t OOV={oov}")
