# 전지면/recsys_mvp/nl_search.py
    def score_all(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for tok in set(tokenize_ko(query)):
            idf = self.idf.get(tok)
            if idf is None:
                continue
            for idx, tf in self.postings[tok]:
                dl_norm = 1.0 - self.b + self.b * (self.doc_len[idx] / self.avgdl)
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * dl_norm)
        return scores


def zscore_fuse(rerank_scores: dict, rec_scores: dict, w_rel: float = 0.8, w_rec: float = 0.2, r_min: float = 0.05):
    kept = [(pid, rerank_scores[pid], rec_scores[pid]) for pid in rec_scores if rerank_scores.get(pid, 0.0) >= r_min]
    if not kept:
        return []
    r_arr = np.array([x[1] for x in kept], dtype=np.float32)
    s_arr = np.array([x[2] for x in kept], dtype=np.float32)
    r_z = (r_arr - r_arr.mean()) / (r_arr.std() if r_arr.std() > 1e-8 else 1.0)
    s_z = (s_arr - s_arr.mean()) / (s_arr.std() if s_arr.std() > 1e-8 else 1.0)
    fused = [(kept[i][0], float(w_rel * r_z[i] + w_rec * s_z[i]), float(kept[i][1]), float(kept[i][2])) for i in range(len(kept))]
    fused.sort(key=lambda x: (-x[1], x[0]))
    return fused
