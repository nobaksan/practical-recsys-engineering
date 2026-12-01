# 전지면/recsys_mvp/voyanote_rec.py
def char_bigrams(text: str):
    out, prev = [], None
    for ch in (text or "").lower():
        if ch.isalnum():
            if prev is not None:
                out.append(prev + ch)
            prev = ch
        else:
            prev = None
    return out

def build_cbf_neighbors(places, k: int = NEIGHBORS_K):
    docs = sorted(places, key=lambda p: p["id"])
    n, tfs, df = float(len(docs)), [], Counter()
    for d in docs:
        tf = Counter(char_bigrams(f"{d['title']}\n{d.get('overview', '')}"))
        tfs.append(tf); df.update(tf.keys())
    vocab = {g: (i, math.log(n / (1.0 + df[g])))
             for i, g in enumerate(g for g in sorted(df) if math.log(n / (1.0 + df[g])) > 0.0)}
    vecs, postings = [], [[] for _ in range(len(vocab))]
    for pos, tf in enumerate(tfs):
        v = [(vocab[g][0], (1.0 + math.log(tf[g])) * vocab[g][1]) for g in sorted(tf) if g in vocab]
        norm = math.sqrt(sum(w * w for _, w in v)) or 1.0
        v = [(tid, w / norm) for tid, w in v]
        vecs.append(v)
        for tid, w in v:
            postings[tid].append((pos, w))
    neighbors = {}
    for a, da in enumerate(docs):
        acc = [0.0] * len(docs)
        for tid, wa in vecs[a]:
            for b, wb in postings[tid]:
                acc[b] += wa * wb
        scored = [(db["id"], round(acc[b] + (SAME_KIND_BONUS if da["kind"] == db["kind"] else 0.0)
                   + (SAME_CAT_BONUS if da["category"] and da["category"] == db["category"] else 0.0), 6))
                  for b, db in enumerate(docs) if b != a]
        scored = sorted((x for x in scored if x[1] > 0.0), key=lambda x: (-x[1], x[0]))
        neighbors[da["id"]] = scored[:k]
    return neighbors, len(vocab)
