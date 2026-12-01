"""local-travel 자연어 검색 + 추천 결합 파이프라인 회귀 테스트."""
from recsys_mvp.data_local_travel import load_local_travel_places
from recsys_mvp.nl_search import (
    BM25Index,
    CrossRerankerLite,
    DenseIndex,
    SearchOrchestrator,
    SharedRanker,
    compute_eval_metrics,
    load_queries,
    zscore_fuse,
)


def test_load_queries_and_metrics():
    queries = load_queries()
    assert len(queries) == 72
    assert sum(1 for q in queries if q.get("reference_only")) == 2
    m = compute_eval_metrics([129703, 999999], {"129703": 2, "1177980": 1}, n_grade2=1, k=10)
    assert m["hit"] == 1.0 and m["mrr"] == 1.0 and m["cap_r"] == 1.0 and m["ndcg"] > 0.7


def test_hybrid_search_and_shared_ranker_fusion():
    places = load_local_travel_places()
    bm25 = BM25Index(places)
    dense = DenseIndex(places, dim=32, seed=1)
    reranker = CrossRerankerLite(bm25, dense)
    ranker = SharedRanker()
    orch = SearchOrchestrator(places, bm25, dense, reranker, ranker)

    ask = {"sido": "서울", "sigungu": "용산구", "preset": "WITH_KIDS", "budget_min": 240, "outdoor_blocked": True}
    res = orch.search("비 오는 날 아이랑 갈 만한 실내", ask, k=100, rerank_n=20, max_out=10)
    assert res["mode"] == "HYBRID_RERANK"
    assert res["hint"] is None
    assert len(res["cards"]) > 0
    assert res["tally"].get("weather", 0) >= 0

    fused = zscore_fuse({1: 0.9, 2: 0.01}, {1: 0.5, 2: 0.9}, r_min=0.05)
    assert [x[0] for x in fused] == [1]


def test_graceful_degradation_and_circuit_breaker():
    places = load_local_travel_places()[:300]
    bm25 = BM25Index(places)
    dense = DenseIndex(places, dim=16, seed=1)
    reranker = CrossRerankerLite(bm25, dense)
    ranker = SharedRanker()
    orch = SearchOrchestrator(places, bm25, dense, reranker, ranker)
    ask = {"sido": "서울", "budget_min": 240}

    r1 = orch.search("성당", ask, inject_failure=["reranker"])
    assert r1["mode"] == "HYBRID"
    r2 = orch.search("성당", ask, inject_failure=["embedder"])
    assert r2["mode"] == "KEYWORD"
    for _ in range(3):
        r3 = orch.search("성당", ask, inject_failure=["opensearch"])
        assert r3["mode"] == "UNAVAILABLE" and r3["hint"] == "SEARCH_UNAVAILABLE"
    # 회로 차단기 개방 상태에서는 실패 주입 없이도 즉시 UNAVAILABLE 반환
    r4 = orch.search("성당", ask)
    assert r4["mode"] == "UNAVAILABLE"
