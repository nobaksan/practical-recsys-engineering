"""local-travel 10,415곳 + 72질의(gold v2) 자연어 검색 & 추천 결합 벤치마크."""
from collections import defaultdict
import time

import numpy as np

from recsys_mvp.data_local_travel import load_local_travel_places
from recsys_mvp.nl_search import (
    BM25Index,
    CrossRerankerLite,
    DenseIndex,
    HybridSearcher,
    SearchOrchestrator,
    SharedRanker,
    compute_eval_metrics,
    load_queries,
)


def _eval_retriever(places, queries, scorer_fn, k=10):
    scored = []
    by_tag = defaultdict(list)
    for q in queries:
        if q.get("reference_only"):
            continue
        cids = scorer_fn(q["query"])
        m = compute_eval_metrics(cids, q["relevant"], q["n_grade2"], k=k)
        scored.append(m)
        for tag in q.get("tags", []):
            by_tag[tag].append(m["ndcg"])
    summary = {
        "n": len(scored),
        "ndcg": float(np.mean([m["ndcg"] for m in scored])),
        "hit": float(np.mean([m["hit"] for m in scored])),
        "cap_r": float(np.mean([m["cap_r"] for m in scored])),
        "mrr": float(np.mean([m["mrr"] for m in scored])),
    }
    tag_means = {t: float(np.mean(vs)) for t, vs in sorted(by_tag.items())}
    return summary, tag_means


def run():
    t0 = time.time()
    places = load_local_travel_places()
    queries = load_queries()
    bm25 = BM25Index(places)
    dense = DenseIndex(places, dim=64, seed=42)
    hybrid = HybridSearcher(bm25, dense, w_bm25=0.55, w_dense=0.45)
    reranker = CrossRerankerLite(bm25, dense)
    ranker = SharedRanker()
    orch = SearchOrchestrator(places, bm25, dense, reranker, ranker)

    n_ref = sum(1 for q in queries if q.get("reference_only"))
    print("=== local-travel 자연어 검색 평가 요약 ===")
    print(f"장소 코퍼스: {len(places):,}곳 | 전체 질의: {len(queries)}개 (reference_only {n_ref}개 제외 n={len(queries) - n_ref})")

    def bm25_fn(q_text):
        hits = hybrid.search(q_text, k=50, use_dense=False)
        return [places[pid]["content_id"] for pid, _ in hits]

    def dense_fn(q_text):
        s = dense.score_all(q_text)
        top = np.argpartition(-s, 50)[:50]
        top = top[np.argsort(-s[top])]
        return [places[int(pid)]["content_id"] for pid in top]

    def hybrid_fn(q_text):
        hits = hybrid.search(q_text, k=50, use_dense=True)
        return [places[pid]["content_id"] for pid, _ in hits]

    def rerank20_fn(q_text):
        hits = hybrid.search(q_text, k=50, use_dense=True)
        top20 = [pid for pid, _ in hits[:20]]
        rr = reranker.score_candidates(q_text, places, top20)
        ordered = sorted(top20, key=lambda pid: (-rr[pid], pid))
        return [places[pid]["content_id"] for pid in ordered]

    methods = [
        ("BM25", bm25_fn),
        ("Dense", dense_fn),
        ("Hybrid", hybrid_fn),
        ("Hybrid+RR20", rerank20_fn),
    ]

    print("\n=== 검색 조합 비교 (gold v2, n=70) ===")
    print(f"{'조합':<14} {'nDCG@10':>8} {'Hit@10':>8} {'CapR@10':>9} {'MRR@10':>8}")
    tag_table = {}
    for name, fn in methods:
        s, tmeans = _eval_retriever(places, queries, fn, k=10)
        tag_table[name] = tmeans
        print(f"{name:<14} {s['ndcg']:>8.4f} {s['hit']:>8.4f} {s['cap_r']:>9.4f} {s['mrr']:>8.4f}")

    tags = sorted(next(iter(tag_table.values())).keys())
    print("\n=== 질의 유형별 nDCG@10 ===")
    print(f"{'조합':<14} " + " ".join(f"{t:>7}" for t in tags))
    for name, _ in methods:
        print(f"{name:<14} " + " ".join(f"{tag_table[name][t]:>7.3f}" for t in tags))

    print("\n=== 6단계 파이프라인 & 장애 강등 데모 ===")
    demos = [
        ("비 오는 날 아이랑 갈 만한 실내", {"sido": "서울", "sigungu": "종로구", "preset": "WITH_KIDS", "budget_min": 240, "outdoor_blocked": True}),
        ("국중박 어린이박물관", {"sido": "서울", "sigungu": "용산구", "preset": "WITH_KIDS", "budget_min": 120, "outdoor_blocked": False}),
        ("lotte world tower 전망대", {"sido": "서울", "sigungu": "송파구", "preset": "DATE", "budget_min": 240, "outdoor_blocked": False}),
    ]
    for q_text, ask in demos:
        res = orch.search(q_text, ask, k=200, rerank_n=20, max_out=3)
        titles = [f"{places[pid]['title']}({fused:+.2f})" for pid, fused, _r, _s in res["cards"]]
        print(f"질의='{q_text}' | mode={res['mode']} | tally={res['tally']} | top3={titles}")

    for inject, label in [(["reranker"], "리랭커 장애"), (["embedder"], "임베더 장애"), (["opensearch"], "검색엔진 장애")]:
        res = orch.search("비 오는 날 아이랑 갈 만한 실내", demos[0][1], inject_failure=inject)
        print(f"장애 시뮬({label}) -> mode={res['mode']}, hint={res['hint']}, cards={len(res['cards'])}")

    print(f"\n총 실행 시간: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    run()
