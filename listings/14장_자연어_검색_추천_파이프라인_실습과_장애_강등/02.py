# 전지면/recsys_mvp/nl_search.py
    def search(self, query: str, ask: dict, k: int = 200, rerank_n: int = 20, max_out: int = 20,
               r_min: float = 0.05, inject_failure=None):
        fail_set = set(inject_failure or ())
        if "opensearch" in fail_set or self.breaker.is_open("opensearch"):
            if "opensearch" in fail_set:
                self.breaker.record_failure("opensearch")
            return {"mode": "UNAVAILABLE", "cards": [], "tally": {}, "hint": "SEARCH_UNAVAILABLE"}
        self.breaker.record_success("opensearch")

        use_dense = "embedder" not in fail_set and not self.breaker.is_open("embedder")
        self.breaker.record_failure("embedder") if "embedder" in fail_set else self.breaker.record_success("embedder")

        hits = self.hybrid.search(query, k=k, use_dense=use_dense)
        if not hits:
            return {"mode": "HYBRID" if use_dense else "KEYWORD", "cards": [], "tally": {}, "hint": "NO_MATCH"}
        passed, tally = self.ranker.rank(self.places, [pid for pid, _ in hits], ask)
        if not passed:
            return {"mode": "HYBRID" if use_dense else "KEYWORD", "cards": [], "tally": tally, "hint": "ALL_FILTERED"}

        rec_map = dict(passed)
        if not use_dense:
            return {"mode": "KEYWORD", "cards": [(p, rec_map[p], 0.0, rec_map[p]) for p, _ in passed[:max_out]], "tally": tally, "hint": None}
        if "reranker" in fail_set or self.breaker.is_open("reranker"):
            if "reranker" in fail_set:
                self.breaker.record_failure("reranker")
            return {"mode": "HYBRID", "cards": [(p, rec_map[p], 0.0, rec_map[p]) for p, _ in passed[:max_out]], "tally": tally, "hint": None}
        self.breaker.record_success("reranker")

        top_for_rr = [pid for pid, _ in passed[:rerank_n]]
        fused = zscore_fuse(self.reranker.score_candidates(query, self.places, top_for_rr), {p: rec_map[p] for p in top_for_rr}, r_min=r_min)
        return {"mode": "HYBRID_RERANK", "cards": fused[:max_out], "tally": tally, "hint": None if fused else "NO_MATCH"}
