# 실행_환경/memebox_lab/evaluate.py
def score(recs, test, k=10):
    hit = rec = cov = 0.0
    for u, tgt in test.items():
        r = [i for i, _ in recs.get(u, [])][:k]
        cov += bool(r)
        h = len(tgt.intersection(r))
        hit += h > 0
        rec += h / len(tgt)
    n = len(test)
    return {"HR@10": hit / n, "R@10": rec / n, "커버리지": cov / n}
