"""local-travel 실제 장소 데이터 로더 및 AirSPACE 도메인 여정 시뮬레이터.

대상 데이터: data/local_travel_places.jsonl (한국 10,415개 장소, TourAPI 기반).
NAVER AirSPACE 발표의 장소 도메인 4대 특성(롱테일 10/70/20, 지역 이동,
텍스트 외 잠재 의도, 카테고리 한정)을 반영한 학습·평가 세트를 생성한다.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

DEFAULT_PLACES_PATH = Path(__file__).resolve().parent.parent / "data" / "local_travel_places.jsonl"

PLACE_ACTIONS = ["click", "save", "share", "route", "visit"]
ACTION_WEIGHTS = {"click": 1.0, "save": 1.5, "share": 1.6, "route": 1.8, "visit": 2.0}

# local-travel 프리셋에 대응하는 페르소나별 선호 카테고리 묶음
PERSONA_CATS = {
    "가족나들이": ["공원", "박물관 미술관 전시", "체험", "한식", "레포츠 산책길"],
    "카페데이트": ["카페 디저트", "고궁 성곽 유적", "세계음식", "박물관 미술관 전시"],
    "자연산책": ["레포츠 산책길", "공원", "섬 강 항구", "야영 캠핑", "한식"],
    "미식투어": ["한식", "세계음식", "카페 디저트"],
    "문화탐방": ["박물관 미술관 전시", "고궁 성곽 유적", "사찰 종교", "카페 디저트"],
    "캠핑레포츠": ["야영 캠핑", "레포츠 산책길", "공원", "한식"],
}


def load_local_travel_places(path=None):
    """local_travel_places.jsonl → 0-indexed id 가 부여된 장소 리스트."""
    p = Path(path) if path else DEFAULT_PLACES_PATH
    places = []
    with open(p, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            row = json.loads(line)
            sido = row.get("sido") or ""
            sigungu = row.get("sigungu") or ""
            title = row.get("title") or ""
            kind = row.get("kind") or ""
            cat = row.get("category") or ""
            overview = (row.get("overview") or "").strip()
            raw_text = (row.get("text") or "").strip()
            rich_text = f"{title} {kind} {cat} {sido} {sigungu} {overview}".strip() or raw_text
            places.append({
                "id": idx,
                "raw_id": row.get("id", idx),
                "content_id": row.get("content_id"),
                "title": title,
                "kind": kind,
                "category": cat,
                "sido": sido,
                "sigungu": sigungu,
                "region": f"{sido} {sigungu}".strip(),
                "addr": row.get("addr") or "",
                "overview": overview,
                "text": rich_text,
            })
    return places


def build_place_text_embeddings(places, dim=64, seed=42):
    """장소 텍스트(제목·카테고리·지역·개요)의 TF-IDF + SVD 고정 임베딩 (N, dim)."""
    docs = [p["text"] for p in places]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, max_features=16000)
    tfidf = vec.fit_transform(docs)
    n_comp = min(dim, tfidf.shape[1] - 1, len(places) - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    emb = svd.fit_transform(tfidf).astype(np.float32)
    if emb.shape[1] < dim:
        pad = np.zeros((emb.shape[0], dim - emb.shape[1]), dtype=np.float32)
        emb = np.concatenate([emb, pad], axis=1)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-8)
    return emb


def simulate_place_journeys(places, n_users=2500, seq_range=(14, 28), seed=42, eval_ratio=0.2):
    """AirSPACE 도메인 특성(롱테일 10/70/20·지역이동·잠재의도)을 반영한 유저 여정 생성.

    반환: (train_users, eval_users, meta)
      - bottom 20% 장소는 cold_ids 로 분리되어 학습/입력 이력에 전혀 등장하지 않고
        일부 평가 유저의 holdout 정답으로만 출제된다(누수 없는 콜드 POI 검증).
      - 잠재 테마(latent_themes)는 카테고리와 무관하게 묶여 있어 텍스트만으로는
        포착하기 어렵고 유저 공동방문 그래프를 통해서만 연결된다.
    """
    rng = np.random.default_rng(seed)
    n_places = len(places)
    perm = rng.permutation(n_places)
    n_head = int(n_places * 0.10)
    n_cold = int(n_places * 0.20)
    head_set = set(perm[:n_head].tolist())
    cold_set = set(perm[-n_cold:].tolist())
    warm_ids = [i for i in range(n_places) if i not in cold_set]

    # 기본 롱테일 샘플링 가중치 (상위 10% 집중, 70% 희소)
    base_pop = np.zeros(n_places, dtype=np.float64)
    for i in warm_ids:
        base_pop[i] = 6.0 if i in head_set else 1.0

    # 잠재 공동방문 테마 16개 (텍스트에 없는 공동소비 의도 — 서로 다른 카테고리 혼합)
    n_themes = 16
    theme_places = {}
    place_to_theme = {}
    warm_shuffled = rng.permutation(warm_ids).tolist()
    theme_size = 45
    for t in range(n_themes):
        chunk = warm_shuffled[t * theme_size:(t + 1) * theme_size]
        if len(chunk) >= 10:
            theme_places[t] = chunk
            for pid in chunk:
                place_to_theme[pid] = t

    # 인덱스 구축
    by_region = {}
    by_cat = {}
    by_region_cat = {}
    for p in places:
        r, c, pid = p["region"], p["category"], p["id"]
        if pid in cold_set:
            continue
        by_region.setdefault(r, []).append(pid)
        by_cat.setdefault(c, []).append(pid)
        by_region_cat.setdefault((r, c), []).append(pid)

    cold_by_region_cat = {}
    cold_by_cat = {}
    for pid in cold_set:
        p = places[pid]
        cold_by_region_cat.setdefault((p["region"], p["category"]), []).append(pid)
        cold_by_cat.setdefault(p["category"], []).append(pid)

    valid_regions = [r for r, ids in by_region.items() if len(ids) >= 20]
    persona_names = list(PERSONA_CATS.keys())
    n_eval = int(n_users * eval_ratio)
    n_train = n_users - n_eval

    def _pick(pool):
        w = base_pop[pool]
        p = w / w.sum()
        return int(rng.choice(pool, p=p))

    users = []
    for uid in range(n_users):
        is_eval = uid >= n_train
        persona = persona_names[int(rng.integers(len(persona_names)))]
        pref_cats = PERSONA_CATS[persona]
        home_region = valid_regions[int(rng.integers(len(valid_regions)))]
        theme_id = int(rng.integers(len(theme_places))) if uid % 2 == 0 else None

        L = int(rng.integers(*seq_range))
        events = []
        for t in range(L - 1):
            # 35% 확률로 잠재 테마 클러스터 소비(유저가 있는 경우)
            if theme_id is not None and rng.random() < 0.42:
                pid = int(rng.choice(theme_places[theme_id]))
            else:
                cat = pref_cats[int(rng.integers(len(pref_cats)))]
                # 70% 주 활동 지역, 30% 타 지역
                use_home = rng.random() < 0.70
                pool = by_region_cat.get((home_region, cat)) if use_home else None
                if not pool:
                    pool = by_cat.get(cat) or by_region.get(home_region) or warm_ids
                pid = _pick(pool)

            act = str(rng.choice(PLACE_ACTIONS, p=[0.40, 0.20, 0.12, 0.16, 0.12]))
            events.append({"item": pid, "action": act, "region": places[pid]["region"], "ts": t})

        # 마지막 holdout 이벤트 생성
        hist_set = {e["item"] for e in events}
        target_type = "warm_cat"
        target_pid = None

        if is_eval and rng.random() < 0.16:
            # 콜드 POI 정답 (학습·입력 이력에 0회 등장)
            cat = pref_cats[int(rng.integers(len(pref_cats)))]
            cpool = cold_by_region_cat.get((home_region, cat)) or cold_by_cat.get(cat)
            if cpool:
                target_pid = int(rng.choice(cpool))
                target_type = "cold_poi"

        if target_pid is None and theme_id is not None and rng.random() < 0.45:
            cand_theme = [pid for pid in theme_places[theme_id] if pid not in hist_set]
            if cand_theme:
                target_pid = int(rng.choice(cand_theme))
                target_type = "latent_theme"

        if target_pid is None:
            cat = pref_cats[int(rng.integers(len(pref_cats)))]
            cross = rng.random() < 0.35
            if not cross:
                pool = [i for i in by_region_cat.get((home_region, cat), []) if i not in hist_set]
            else:
                alt_region = valid_regions[int(rng.integers(len(valid_regions)))]
                pool = [i for i in by_region_cat.get((alt_region, cat), []) if i not in hist_set]
            if not pool:
                pool = [i for i in (by_cat.get(cat) or warm_ids) if i not in hist_set]
            target_pid = _pick(pool)
            target_type = "cross_region" if cross else "warm_cat"

        events.append({
            "item": target_pid,
            "action": "visit",
            "region": places[target_pid]["region"],
            "ts": L - 1,
        })
        users.append({
            "uid": uid,
            "persona": persona,
            "home_region": home_region,
            "theme_id": theme_id,
            "target_type": target_type,
            "is_cold_target": target_pid in cold_set,
            "is_latent_target": target_type == "latent_theme",
            "is_cross_region": places[target_pid]["region"] != home_region,
            "events": events,
        })

    train_users = users[:n_train]
    eval_users = users[n_train:]
    meta = {
        "n_places": n_places,
        "n_head": len(head_set),
        "n_cold": len(cold_set),
        "n_warm": len(warm_ids),
        "cold_set": cold_set,
        "n_themes": len(theme_places),
        "n_train_users": len(train_users),
        "n_eval_users": len(eval_users),
    }
    return train_users, eval_users, meta
