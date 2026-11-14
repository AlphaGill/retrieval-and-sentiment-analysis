import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import code as cw
rows = cw.load_tsv(cw.TRAIN_FILE)
tr, dv = cw.split_train_dev(rows)
print(len(tr), len(dv))
t0 = time.time()
m = cw.BaselineSVM().fit([r[1] for r in tr], [r[2] for r in tr])
for name, data in [("train", tr), ("dev", dv)]:
    s = cw.per_class_scores([r[2] for r in data], m.predict([r[1] for r in data]))
    print(name, {k: tuple(round(x, 3) for x in v) for k, v in s.items()})
print("time", time.time() - t0)
