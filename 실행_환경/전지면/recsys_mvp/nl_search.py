"""local-travel 자연어 검색 + 추천 결합 파이프라인 축소판.

docs/search/spec.md §16 의 6단계 흐름과 장애 강등을 재현한다:
  1. 하이브리드 검색 (BM25 + Dense vector, min-max 정규화 결합)
  2. 장소 메타 로드
  3. 공유 랭커 (탈락 조건 tally + '지금 출발 가능' 점수 S)
  4. 크로스인코더 경량 리랭커 (상위 N개 → 관련도 점수 r)
  5. 관련도 문턱 r_min 필터링
  6. z-정규화 후기 퓨전: 0.8 * z(r) + 0.2 * z(S)
"""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import time

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

DEFAULT_QUERIES_PATH = Path(__file__).resolve().parent.parent / "data" / "local_travel_queries.jsonl"
_TOKEN_RX = re.compile(r"[a-z0-9]+|[가-힣]+")


def load_queries(path=None):
    """local_travel_queries.jsonl 로드 (72질의, q48·q49 reference_only 포함)."""
    p = Path(path) if path else DEFAULT_QUERIES_PATH
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tokenize_ko(text: str):
    """한글/영숫자 어절 + 3글자 이상 한글 어절의 2-gram 분해(띄어쓰기·복합명사 대응)."""
    toks = _TOKEN_RX.findall((text or "").lower())
    out = list(toks)
    for t in toks:
        if len(t) >= 3 and "가" <= t[0] <= "힣":
            for i in range(len(t) - 1):
                out.append(t[i : i + 2])
    return out


class BM25Index:
    """필드 가중치를 반영한 경량 BM25 역색인."""

    def __init__(self, places, k1: float = 1.2, b: float = 0.75):
        self.places = places
        self.k1 = k1
        self.b = b
        self.n_docs = len(places)
        self.postings = defaultdict(list)
        self.doc_len = np.zeros(self.n_docs, dtype=np.float32)
        self.idf = {}

        df = Counter()
        for idx, p in enumerate(places):
            tf = Counter()
            for tok in tokenize_ko(p["title"]):
                tf[tok] += 3.0
            for tok in tokenize_ko(f"{p['category']} {p['kind']}"):
                tf[tok] += 2.0
            for tok in tokenize_ko(f"{p['sido']} {p['sigungu']}"):
                tf[tok] += 1.5
            for tok in tokenize_ko(p.get("overview", "")[:400]):
                tf[tok] += 0.6
            self.doc_len[idx] = sum(tf.values()) or 1.0
            for tok, cnt in tf.items():
                self.postings[tok].append((idx, cnt))
                df[tok] += 1

        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 1.0
        for tok, freq in df.items():
            self.idf[tok] = math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))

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


class DenseIndex:
    """문자 n-gram TF-IDF + SVD 밀집 벡터 색인(질의 인코더 포함)."""

    def __init__(self, places, dim: int = 64, seed: int = 42):
        docs = [
            f"{p['title']} {p['kind']} {p['category']} {p['sido']} {p['sigungu']} {p.get('overview', '')[:400]}"
            for p in places
        ]
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, max_features=16000)
        mat = self.vec.fit_transform(docs)
        n_comp = min(dim, mat.shape[1] - 1, len(places) - 1)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=seed)
        emb = self.svd.fit_transform(mat).astype(np.float32)
        self.doc_vecs = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)

    def encode_query(self, query: str) -> np.ndarray:
        q_mat = self.vec.transform([query])
        q_emb = self.svd.transform(q_mat).astype(np.float32)[0]
        return q_emb / max(float(np.linalg.norm(q_emb)), 1e-8)

    def score_all(self, query: str) -> np.ndarray:
        qv = self.encode_query(query)
        return self.doc_vecs @ qv


def _min_max(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-9:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - lo) / (hi - lo)


class HybridSearcher:
    """OpenSearch places-hybrid(min_max 정규화 + BM25/Dense 결합) 축소판."""

    def __init__(self, bm25: BM25Index, dense: DenseIndex, w_bm25: float = 0.55, w_dense: float = 0.45):
        self.bm25 = bm25
        self.dense = dense
        self.w_bm25 = w_bm25
        self.w_dense = w_dense

    def search(self, query: str, k: int = 200, use_dense: bool = True):
        bm = self.bm25.score_all(query)
        if not use_dense:
            top = np.argpartition(-bm, min(k, len(bm) - 1))[:k]
            top = top[np.argsort(-bm[top])]
            return [(int(i), float(bm[i])) for i in top if bm[i] > 0.0]

        dn = self.dense.score_all(query)
        comb = self.w_bm25 * _min_max(bm) + self.w_dense * _min_max(dn)
        top = np.argpartition(-comb, min(k, len(comb) - 1))[:k]
        top = top[np.argsort(-comb[top])]
        return [(int(i), float(comb[i])) for i in top]


PRESET_CATS = {
    "WITH_KIDS": {"박물관 미술관 전시", "공원", "체험", "레포츠 산책길", "도서관 문화공간"},
    "INDOOR": {"박물관 미술관 전시", "카페 디저트", "도서관 문화공간", "온천 스파"},
    "DATE": {"카페 디저트", "고궁 성곽 유적", "박물관 미술관 전시", "세계음식"},
}
OUTDOOR_CATS = {"공원", "야영 캠핑", "레포츠 산책길", "산 계곡 폭포", "섬 강 항구"}


class SharedRanker:
    """recommend::rank 축소판 — 탈락 조건 tally + '지금 출발 가능' 점수 S."""

    def rank(self, places, cand_ids, ask: dict):
        tally = Counter()
        passed = []
        closed = ask.get("closed_ids") or set()
        sido = ask.get("sido")
        sigungu = ask.get("sigungu")
        budget_min = ask.get("budget_min", 240)
        outdoor_blocked = bool(ask.get("outdoor_blocked", False))
        preset = ask.get("preset")
        pref_cats = PRESET_CATS.get(preset, set()) if preset else set()

        for pid in cand_ids:
            p = places[pid]
            if pid in closed:
                tally["closed"] += 1
                continue
            if budget_min <= 120 and sido and p["sido"] != sido:
                tally["budget"] += 1
                continue
            if outdoor_blocked and (p["category"] in OUTDOOR_CATS or p["kind"] == "레포츠"):
                tally["weather"] += 1
                continue

            s = 0.25
            if sigungu and p["sigungu"] == sigungu:
                s += 0.40
            elif sido and p["sido"] == sido:
                s += 0.20
            if pref_cats and p["category"] in pref_cats:
                s += 0.25
            if p.get("overview"):
                s += 0.10
            passed.append((pid, s))
        return passed, dict(tally)


class CrossRerankerLite:
    """TEI 크로스인코더 리랭커(bge-reranker-v2-m3) 경량 대역."""

    def __init__(self, bm25: BM25Index, dense: DenseIndex):
        self.bm25 = bm25
        self.dense = dense

    def score_candidates(self, query: str, places, cand_ids):
        q_clean = re.sub(r"\s+", "", query.lower())
        q_words = set(re.findall(r"[a-z0-9]+|[가-힣]+", query.lower()))
        q_bg = {q_clean[i : i + 2] for i in range(max(0, len(q_clean) - 1))}
        bm_all = self.bm25.score_all(query)
        dn_all = self.dense.score_all(query)
        bm_max = max(float(bm_all.max()), 1e-6)

        out = {}
        for pid in cand_ids:
            p = places[pid]
            t_clean = re.sub(r"\s+", "", p["title"].lower())
            doc_words = set(re.findall(r"[a-z0-9]+|[가-힣]+", f"{p['title']} {p['category']} {p['sigungu']}".lower()))
            t_bg = {t_clean[i : i + 2] for i in range(max(0, len(t_clean) - 1))}

            exact = 1.0 if q_clean and q_clean in t_clean else 0.0
            word_cov = len(q_words & doc_words) / max(len(q_words), 1)
            bg_ov = len(q_bg & t_bg) / max(len(q_bg), 1) if q_bg else 0.0
            bm_norm = float(bm_all[pid]) / bm_max
            dn_s = max(0.0, float(dn_all[pid]))
            out[pid] = 0.35 * exact + 0.25 * word_cov + 0.15 * bg_ov + 0.15 * dn_s + 0.10 * bm_norm
        return out


def zscore_fuse(rerank_scores: dict, rec_scores: dict, w_rel: float = 0.8, w_rec: float = 0.2, r_min: float = 0.05):
    """관련도 문턱 r_min 필터 후 0.8*z(r) + 0.2*z(S) 로 최종 순위 산출."""
    kept = [(pid, rerank_scores[pid], rec_scores[pid]) for pid in rec_scores if rerank_scores.get(pid, 0.0) >= r_min]
    if not kept:
        return []
    r_arr = np.array([x[1] for x in kept], dtype=np.float32)
    s_arr = np.array([x[2] for x in kept], dtype=np.float32)
    r_z = (r_arr - r_arr.mean()) / (r_arr.std() if r_arr.std() > 1e-8 else 1.0)
    s_z = (s_arr - s_arr.mean()) / (s_arr.std() if s_arr.std() > 1e-8 else 1.0)
    fused = [
        (kept[i][0], float(w_rel * r_z[i] + w_rec * s_z[i]), float(kept[i][1]), float(kept[i][2]))
        for i in range(len(kept))
    ]
    fused.sort(key=lambda x: (-x[1], x[0]))
    return fused


class CircuitBreaker:
    """연속 3회 실패 시 30초 동안 해당 부품 호출을 건너뛰는 회로 차단기."""

    def __init__(self, threshold: int = 3, cooldown_sec: float = 30.0):
        self.threshold = threshold
        self.cooldown_sec = cooldown_sec
        self.failures = defaultdict(int)
        self.open_until = defaultdict(float)

    def is_open(self, name: str, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        return t < self.open_until[name]

    def record_success(self, name: str):
        self.failures[name] = 0

    def record_failure(self, name: str, now: float | None = None):
        t = time.monotonic() if now is None else now
        self.failures[name] += 1
        if self.failures[name] >= self.threshold:
            self.open_until[name] = t + self.cooldown_sec


class SearchOrchestrator:
    """spec.md §16.4~16.6 의 6단계 파이프라인과 장애 강등 오케스트레이터."""

    def __init__(self, places, bm25: BM25Index, dense: DenseIndex, reranker: CrossRerankerLite, ranker: SharedRanker):
        self.places = places
        self.hybrid = HybridSearcher(bm25, dense)
        self.reranker = reranker
        self.ranker = ranker
        self.breaker = CircuitBreaker()

    def search(self, query: str, ask: dict, k: int = 200, rerank_n: int = 20, max_out: int = 20,
               r_min: float = 0.05, inject_failure=None):
        fail_set = set(inject_failure or ())
        if "opensearch" in fail_set or self.breaker.is_open("opensearch"):
            if "opensearch" in fail_set:
                self.breaker.record_failure("opensearch")
            return {"mode": "UNAVAILABLE", "cards": [], "tally": {}, "hint": "SEARCH_UNAVAILABLE"}
        self.breaker.record_success("opensearch")

        use_dense = "embedder" not in fail_set and not self.breaker.is_open("embedder")
        if "embedder" in fail_set:
            self.breaker.record_failure("embedder")
        else:
            self.breaker.record_success("embedder")

        hits = self.hybrid.search(query, k=k, use_dense=use_dense)
        if not hits:
            mode = "HYBRID" if use_dense else "KEYWORD"
            return {"mode": mode, "cards": [], "tally": {}, "hint": "NO_MATCH"}

        cand_ids = [pid for pid, _ in hits]
        passed, tally = self.ranker.rank(self.places, cand_ids, ask)
        if not passed:
            mode = "HYBRID" if use_dense else "KEYWORD"
            return {"mode": mode, "cards": [], "tally": tally, "hint": "ALL_FILTERED"}

        rec_map = dict(passed)
        if not use_dense:
            cards = [(pid, rec_map[pid], 0.0, rec_map[pid]) for pid, _ in passed[:max_out]]
            return {"mode": "KEYWORD", "cards": cards, "tally": tally, "hint": None}

        if "reranker" in fail_set or self.breaker.is_open("reranker"):
            if "reranker" in fail_set:
                self.breaker.record_failure("reranker")
            cards = [(pid, rec_map[pid], 0.0, rec_map[pid]) for pid, _ in passed[:max_out]]
            return {"mode": "HYBRID", "cards": cards, "tally": tally, "hint": None}
        self.breaker.record_success("reranker")

        top_for_rr = [pid for pid, _ in passed[:rerank_n]]
        rr_scores = self.reranker.score_candidates(query, self.places, top_for_rr)
        fused = zscore_fuse(rr_scores, {pid: rec_map[pid] for pid in top_for_rr}, r_min=r_min)
        if not fused:
            return {"mode": "HYBRID_RERANK", "cards": [], "tally": tally, "hint": "NO_MATCH"}
        return {"mode": "HYBRID_RERANK", "cards": fused[:max_out], "tally": tally, "hint": None}


def compute_eval_metrics(ranked_cids, rel: dict, n_grade2: int, k: int = 10) -> dict:
    """search-eval/src/metrics.py 와 동일한 nDCG@K, Hit@K, CapR@K, MRR@K 계산."""
    rel_int = {int(cid): float(g) for cid, g in rel.items()}
    g2 = {cid for cid, g in rel_int.items() if g >= 2.0}
    top = [int(cid) for cid in ranked_cids[:k]]
    hit2 = sum(1 for cid in top if cid in g2)
    rr = 0.0
    for i, cid in enumerate(top):
        if cid in g2:
            rr = 1.0 / (i + 1)
            break
    dcg = sum((2.0 ** rel_int.get(cid, 0.0) - 1.0) / math.log2(i + 2) for i, cid in enumerate(top))
    ideal = sorted(rel_int.values(), reverse=True)[:k]
    idcg = sum((2.0 ** g - 1.0) / math.log2(i + 2) for i, g in enumerate(ideal))
    return {
        "ndcg": dcg / idcg if idcg > 0 else 0.0,
        "hit": 1.0 if hit2 else 0.0,
        "cap_r": hit2 / min(k, n_grade2) if n_grade2 else 0.0,
        "mrr": rr,
    }
