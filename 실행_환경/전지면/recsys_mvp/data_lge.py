"""LG전자 실제 제품 카탈로그 + 페르소나 여정 시뮬레이터.

아이템: lge.co.kr 사이트맵의 /product/{카테고리}/{모델코드} 8,230개 — 실제 판매 모델.
페르소나: 관심사 그룹(홈시어터·주방·세탁·계절가전·IT·구독케어·B2B)을 뽑고,
회원(로그인)/비회원(게스트) 유형에 따라 세션 수·퍼널 진행률을 다르게 둔다.
surface=유입 채널(CEJ 와 동일 어휘) + business_direct(B2B 경로).
"""
import json
import re

import numpy as np

from .data import register_actions

ACTIONS_LGE = {"PRODUCT_VIEW": "view", "COMPARE_SPECS": "compare", "ADD_TO_CART": "cart",
               "CHECKOUT_START": "checkout", "PURCHASE_SUCCESS": "purchase", "WISHLIST": "wishlist",
               "CHAT_ASK": "chat", "SERVICE_AS": "service"}

CAT_KO = {"tvs": "TV", "projectors": "프로젝터", "home-audio": "홈오디오", "stan-by-me": "스탠바이미",
          "displays": "디스플레이", "refrigerators": "냉장고", "kimchi-refrigerators": "김치냉장고",
          "convertible-refrigerators": "컨버터블냉장고", "winecellar": "와인셀러", "dishwashers": "식기세척기",
          "electric-ranges": "전기레인지", "microwaves-and-ovens": "전자레인지오븐",
          "water-purifiers": "정수기", "small-kitchen-appliances": "소형주방가전", "lg-homebrew": "홈브루",
          "washing-machines": "세탁기", "dryers": "건조기", "all-in-one-laundry": "워시타워",
          "lg-styler": "스타일러", "shoe-care": "슈케어", "system-ironing": "다림질시스템",
          "air-conditioners": "에어컨", "system-air-conditioners": "시스템에어컨",
          "air-purifier": "공기청정기", "system-air-purifier": "시스템공기청정기",
          "humidifying-air-purifier": "가습공기청정기", "dehumidifiers": "제습기",
          "humidifiers": "가습기", "ventilation-system": "환기시스템", "fan": "선풍기",
          "bath-air-system": "욕실환풍기", "notebook": "노트북", "monitors": "모니터",
          "all-in-one-pc-and-desktop": "일체형PC", "vacuum-cleaners": "청소기",
          "lg-tiiun": "틔운", "massage-chairs": "안마의자", "home-iot-product": "홈IoT",
          "mindwellness": "마인드웰니스", "os-seasonal-appliances": "시즌가전",
          "care-solutions": "케어솔루션", "care-accessories": "케어액세서리"}

GROUPS = {  # 페르소나 관심사 → 카테고리 묶음
    "home_theater": ["tvs", "projectors", "home-audio", "stan-by-me", "displays"],
    "kitchen": ["refrigerators", "kimchi-refrigerators", "convertible-refrigerators", "winecellar",
                "dishwashers", "electric-ranges", "microwaves-and-ovens", "water-purifiers",
                "small-kitchen-appliances", "lg-homebrew"],
    "laundry": ["washing-machines", "dryers", "all-in-one-laundry", "lg-styler", "shoe-care",
                "system-ironing"],
    "air": ["air-conditioners", "system-air-conditioners", "air-purifier", "system-air-purifier",
            "humidifying-air-purifier", "dehumidifiers", "humidifiers", "ventilation-system",
            "fan", "bath-air-system"],
    "it": ["notebook", "monitors", "all-in-one-pc-and-desktop"],
    "life": ["vacuum-cleaners", "lg-tiiun", "massage-chairs", "home-iot-product", "mindwellness",
             "os-seasonal-appliances"],
    "care": ["care-solutions", "care-accessories"],
}
PERSONAS = {  # (주 관심사, 보조 관심사, 가중치) — 실제 가전 구매 여정 조합
    "신혼가전": (["kitchen", "laundry", "air"], 0.09),
    "홈시어터": (["home_theater"], 0.18),
    "IT": (["it"], 0.14),
    "계절가전": (["air"], 0.14),
    "주방리모델": (["kitchen"], 0.16),
    "세탁케어": (["laundry"], 0.10),
    "생활가전": (["life"], 0.09),
    "구독케어": (["care"], 0.10),
}
GROUP_OF = {c: g for g, cs in GROUPS.items() for c in cs}
# 유입 매체 — CEJ 채널 + LG 자체 채널. 회원(로그인)과 비회원의 유입 경로가 다르다:
# 비회원은 검색·광고·비교사이트 중심, 회원은 ThinQ 앱·직접방문·베스트샵 오프라인이 크다.
CH_ANON = ["naver_search", "google_organic", "youtube_review", "instagram_ad",
           "danawa_compare", "kakao_talk", "naver_shopping", "coupang", "ai_chat", "direct"]
CH_ANON_P = [0.18, 0.17, 0.15, 0.15, 0.12, 0.08, 0.06, 0.04, 0.03, 0.02]
CH_MEMBER = ["lge_app", "direct", "naver_shopping", "kakao_talk", "bestshop_offline",
             "ai_chat", "naver_search", "danawa_compare", "youtube_review", "google_organic", "instagram_ad"]
CH_MEMBER_P = [0.22, 0.18, 0.11, 0.09, 0.09, 0.09, 0.07, 0.06, 0.05, 0.02, 0.02]
FUNNEL = ["view", "compare", "cart", "checkout", "purchase"]  # 진행 순서
# 퍼널 단계별 도달 확률·진입 확률 — CEJ 분포(view 50%, compare 20%, cart 5%, checkout 3%, purchase 2%)를 재현
FUNNEL_P = [0.55, 0.28, 0.08, 0.05, 0.04]


def parse_catalog(sitemap_path):
    """사이트맵 → 아이템 카탈로그 {sku, cat, series, text}."""
    rx = re.compile(r"/product/([a-z0-9-]+)/([a-z0-9-]+)")
    items, seen = [], set()
    for line in open(sitemap_path):
        m = rx.search(line)
        if not m or m.group(2) in seen:
            continue
        cat, model = m.groups()
        seen.add(model)
        series = re.sub(r"^[0-9]+", "", model)
        series = re.match(r"[a-z]+", series).group(0) if re.match(r"[a-z]+", series) else model[:2]
        toks = " ".join(re.findall(r"[a-z]+|[0-9]+", model))  # 65ur9300ena → "65 ur 9300 ena"
        items.append({"sku": model, "cat": cat, "series": series,
                      "text": f'{CAT_KO.get(cat, cat)} {cat} {series} {model} {toks}'})
    return items


def load_lge(sitemap_path, n_personas=40000, member_ratio=0.4, max_users=None,
             emb_dim=32, max_len=32, seed=0, emb_model=None, texts_path=None):
    register_actions(ACTIONS_LGE.values())
    rng = np.random.default_rng(seed)
    raw = parse_catalog(sitemap_path)
    if texts_path:  # 수집한 실제 상품명/설명 — 모델코드 텍스트 대체
        names = json.load(open(texts_path))
        for it in raw:
            t = names.get(it["sku"])
            if t:
                it["name"] = t["name"]
                it["text"] = f'{t["name"]} {t["desc"][:160]}'
    sku_ids = {it["sku"]: i for i, it in enumerate(raw)}
    by_cat = {}
    for it in raw:
        by_cat.setdefault(it["cat"], []).append(it)
    series_ids = {s: i for i, s in enumerate({i["series"] for i in raw})}

    items = [{"id": i, "sku": it["sku"], "topic": -1, "author": series_ids[it["series"]],
              "type": it["cat"], "pop": 1.0,
              "name": it.get("name", it["sku"])} for i, it in enumerate(raw)]

    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform([i["text"] for i in raw])
    emb = TruncatedSVD(emb_dim, random_state=seed).fit_transform(X)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)

    pname = np.array(list(PERSONAS))
    pweights = np.array([v[1] for v in PERSONAS.values()]); pweights /= pweights.sum()
    ts0 = 1760000000

    users = []
    for uidx in range(n_personas):
        member = rng.random() < member_ratio
        pi = rng.choice(len(pname), p=pweights)
        interests = list(PERSONAS[pname[pi]][0])
        cats = [c for g in interests for c in GROUPS[g] if c in by_cat]
        n_sess = int(rng.integers(2, 7)) if member else int(rng.integers(1, 3))
        evs = []
        t = ts0 + int(rng.integers(0, 20 * 86400))
        chs, chp = (CH_MEMBER, CH_MEMBER_P) if member else (CH_ANON, CH_ANON_P)
        for _ in range(n_sess):
            ch = str(rng.choice(chs, p=chp))
            depth = int(rng.choice(len(FUNNEL), p=FUNNEL_P)) + (1 if member and rng.random() < 0.5 else 0)
            if ch == "ai_chat":
                depth = min(depth + 1, len(FUNNEL) - 1)  # 챗봇 문의는 의도가 뚜렷 — 전환율 높음
            depth = min(depth, len(FUNNEL) - 1)
            n_view = int(rng.integers(1, 5 if member else 3))
            t += int(rng.integers(0, 86400))
            first_item = None
            for _ in range(n_view):  # 세션 내: 여러 상품 view→compare, 일부 퍼널 진행
                cat = str(rng.choice(cats if rng.random() < 0.85 else list(by_cat)))
                it = by_cat[cat][rng.integers(len(by_cat[cat]))]
                if first_item is None:
                    first_item = it
                d = depth if rng.random() < 0.3 else int(rng.choice(2, p=[0.7, 0.3]))
                for a in FUNNEL[:d + 1]:
                    evs.append({"item": sku_ids[it["sku"]], "action": a, "surface": ch, "ts": t})
                    t += int(rng.integers(30, 600))
                if member and rng.random() < 0.08:
                    evs.append({"item": sku_ids[it["sku"]], "action": "wishlist", "surface": ch, "ts": t})
            if ch == "ai_chat" and first_item is not None:  # 챗봇 상담 — 자연어 의도 노출
                evs.append({"item": sku_ids[first_item["sku"]], "action": "chat", "surface": ch, "ts": t})
        # 구매 후 서비스 여정 — 회원이 구매까지 갔으면 일부는 AS/상담 이벤트가 뒤에 온다
        bought = [e["item"] for e in evs if e["action"] == "purchase"]
        if member and bought and rng.random() < 0.35:
            t += int(rng.integers(86400, 30 * 86400))
            b = bought[int(rng.integers(len(bought)))]
            evs.append({"item": b, "action": "service", "surface": "ai_chat", "ts": t})
            t += 300
            evs.append({"item": b, "action": "chat", "surface": "ai_chat", "ts": t})
            if rng.random() < 0.4:  # AS 후 케어솔루션/액세서리 크로스셀 탐색
                cc = by_cat[str(rng.choice(["care-solutions", "care-accessories"]))]
                it = cc[int(rng.integers(len(cc)))]
                for a in FUNNEL[:int(rng.integers(1, 4))]:
                    t += int(rng.integers(60, 600))
                    evs.append({"item": sku_ids[it["sku"]], "action": a, "surface": "ai_chat", "ts": t})
        if len(evs) < 3:
            continue
        evs = sorted(evs, key=lambda e: e["ts"])[-max_len:]
        # 프로필은 정답(마지막 이벤트)을 빼고 만든다 — 넣으면 AlphaRec 입력에 정답이 샌다
        past = evs[:-1]
        liked = [e["item"] for e in past if e["action"] in ("cart", "checkout", "purchase", "wishlist")]
        prof = emb[liked].mean(0) if liked else emb[[e["item"] for e in past]].mean(0)
        users.append({"uid": len(users), "member": bool(member), "persona": pname[pi],
                      "events": evs, "profile": prof.astype(np.float32)})
    if max_users and len(users) > max_users:
        users = [users[i] for i in rng.choice(len(users), max_users, replace=False)]
    if emb_model:  # sentence-transformers 로 아이템 텍스트 밀집 임베딩 (PLUM 프로필용)
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(emb_model, trust_remote_code=True)
        bge = m.encode([it["text"] for it in raw], normalize_embeddings=True,
                       batch_size=64, show_progress_bar=False)
        for i, it in enumerate(items):
            it["bge_emb"] = bge[i].astype(np.float32)
    for i, it in enumerate(items):
        it["text_emb"] = emb[i].astype(np.float32)
        it["pop"] = float(np.log1p(sum(1 for u in users for e in u["events"] if e["item"] == i)))
    n_ev = sum(len(u["events"]) for u in users)
    n_mem = sum(u["member"] for u in users)
    print(f"  lge users={len(users)} (member {n_mem}) items={len(items)} events={n_ev}")
    return users, items, None
