"""보야노트(voyanote.com) 전지면 공유 랭커 및 결정적 CBF 이웃 선계산 파이썬 이식판.

Rust 운영 크레이트 `api/crates/recommend/src/{score.rs, assess.rs, rank.rs, retrieve.rs, cbf.rs}` 의
7단계 탈락 관문(RejectionTally), 7성분 가중합 점수식, 제로섬 프리셋 가중치, 야간 UNKNOWN 배제,
종류 다양성 TOP 3 + MMR(λ=0.8), 다중 지면 중복 제거, 결정적 문자 바이그램 TF-IDF 이웃을 재현한다.
"""
from collections import Counter
import math
import re

STAY_MIN = 60
MAX_WAIT_MIN = 60
NEIGHBORS_K = 30
SAME_KIND_BONUS = 0.10
SAME_CAT_BONUS = 0.05

DEFAULT_WEIGHTS = {
    "access": 0.30,
    "open": 0.20,
    "weather": 0.12,
    "fresh": 0.10,
    "quiet": 0.10,
    "quality": 0.10,
    "benefit": 0.08,
}

BUDGET_MINUTES = {"H2": 120, "H4": 240, "DAY": 600, "UNBOUNDED": 600}
OPEN_SCORES = {"OPEN": 1.0, "CLOSING_SOON": 0.6, "OPENS_SOON": 0.5, "UNKNOWN": 0.45}
INDOOR_CATS = {"박물관 미술관 전시", "카페 디저트", "도서관 문화공간", "온천 스파", "한식", "세계음식"}
MEMORIAL_RX = re.compile(r"묘|자결|순국|의거|현충원|위령|추모")


def preset_weights(preset: str | None) -> dict:
    """프리셋 제로섬 가중치 이동(합 1.00 유지, score.rs 동일)."""
    w = dict(DEFAULT_WEIGHTS)
    if preset == "WITH_KIDS":
        w["quality"] += 0.10
        w["access"] -= 0.10
    elif preset == "HALF_DAY_WALK":
        w["access"] += 0.10
        w["fresh"] -= 0.10
    elif preset in ("FREE", "VALUE_MEAL"):
        w["benefit"] += 0.10
        w["access"] -= 0.10
    return w


def travel_minutes(dist_km: float, driving: bool = False) -> int:
    """직선거리에 1.3 우회 계수를 곱해 이동 시간(분) 산출."""
    eff_m = dist_km * 1000.0 * 1.3
    speed_mps = 7.0 if driving else (1.25 if dist_km <= 1.5 else 5.0)
    return max(1, round(eff_m / (speed_mps * 60.0)))


def enrich_runtime_attrs(places):
    """실제 장소 메타에서 실내/야외, 무료 여부, 예시 거리·운영 상태를 결정적으로 유도."""
    enriched = []
    for p in places:
        cat = p["category"]
        kind = p["kind"]
        ov = p.get("overview", "")
        setting = "INDOOR" if cat in INDOOR_CATS or kind == "문화시설" else "OUTDOOR"
        is_free = ("무료" in ov) or cat in ("공원", "고궁 성곽 유적", "사찰 종교")
        has_image = (p["id"] % 5 != 0)
        has_value_shop = (p["id"] % 3 == 0)
        # 결정적 운영 상태 분포(실제 DB의 OPEN / UNKNOWN / CLOSED_TODAY 비율 모사)
        mod = p["id"] % 10
        hours_state = "CLOSED_TODAY" if mod == 9 else ("UNKNOWN" if mod in (6, 7) else "OPEN")
        days_since_mod = (p["id"] * 7) % 120
        enriched.append({
            **p,
            "setting": setting,
            "free": is_free,
            "has_image": has_image,
            "has_value_shop": has_value_shop,
            "hours_state": hours_state,
            "wait_min": 0,
            "days_since_mod": days_since_mod,
            "report_count": 3 if p["id"] % 250 == 249 else 0,
        })
    return enriched


def estimate_dist_km(origin_sido: str, origin_sigungu: str, place: dict) -> float:
    """좌표 미포함 공개 스냅숏에서 시군구 일치 여부로 결정적 직선거리(km) 근사."""
    jitter = ((place["id"] * 37) % 100) / 25.0  # 0.0 ~ 3.96 km
    if place["sido"] == origin_sido and place["sigungu"] == origin_sigungu:
        return 0.6 + jitter
    if place["sido"] == origin_sido:
        return 7.0 + jitter * 3.0
    return 28.0 + jitter * 6.0


def is_night_hour(hour: int) -> bool:
    return hour >= 21 or hour < 7


def assess_place(place: dict, ask: dict, via: str):
    """assess.rs 의 7단계 관문: 자격 → 신뢰 → 프리셋 → 이동/운영 → 예산 → 날씨 → 점수."""
    if place["category"] == "야영 캠핑":
        return None, "ineligible"
    if place.get("report_count", 0) >= 3 or place.get("status") in ("ENDED", "CANCELED"):
        return None, "trust"

    preset = ask.get("preset")
    dist_km = estimate_dist_km(ask["sido"], ask["sigungu"], place)
    if preset == "WITH_KIDS":
        if place["kind"] not in ("관광지", "문화시설", "레포츠", "음식점"):
            return None, "preset"
        if MEMORIAL_RX.search(place["title"]):
            return None, "preset"
    elif preset == "FREE" and not place["free"]:
        return None, "preset"
    elif preset == "VALUE_MEAL" and not place["has_value_shop"]:
        return None, "preset"
    elif preset == "HALF_DAY_WALK" and dist_km > 5.0:
        return None, "preset"

    trv_min = travel_minutes(dist_km, driving=(preset == "DRIVING"))
    h_state = place["hours_state"]
    wait_min = place.get("wait_min", 0)
    hour = ask.get("hour", 11)
    if h_state in ("CLOSED_TODAY", "CLOSED_FOR_DAY") or wait_min > MAX_WAIT_MIN:
        return None, "closed_today"
    if is_night_hour(hour) and h_state == "UNKNOWN":
        return None, "closed_today"

    budget_min = BUDGET_MINUTES.get(ask.get("budget", "H4"), 240)
    if 2 * trv_min + wait_min + STAY_MIN > budget_min:
        return None, "over_budget"

    outdoor_blocked = bool(ask.get("rainy", False)) or preset == "RAINY_DAY"
    if outdoor_blocked and place["setting"] != "INDOOR":
        return None, "weather"

    comps = {
        "access": math.exp(-trv_min / 40.0),
        "open": OPEN_SCORES.get(h_state, 0.45),
        "weather": 0.9 if place["setting"] == "INDOOR" else (0.5 if ask.get("rainy") else 1.0),
        "fresh": 0.5 ** (max(place["days_since_mod"], 0) / 30.0),
        "quiet": 0.5,
        "quality": (0.4 if place["has_image"] else 0.0) + (0.2 if len(place.get("overview", "")) >= 200 else 0.0),
        "benefit": (0.3 if place["free"] else 0.0) + (0.3 if place["has_value_shop"] else 0.0),
    }
    w = preset_weights(preset)
    score = sum(w[k] * comps[k] for k in w)
    card = {
        "place_id": place["id"],
        "title": place["title"],
        "kind": place["kind"],
        "category": place["category"],
        "region": place["region"],
        "travel_min": trv_min,
        "hours_state": h_state,
        "score": round(score, 6),
        "via": via,
    }
    return card, None


def pick_top3_mmr(cards, lam: float = 0.8):
    """종류가 서로 겹치지 않게 고르되 시군구 중복에 페널티를 주는 MMR(λ=0.8) TOP 3."""
    ordered = sorted(cards, key=lambda c: (-c["score"], c["place_id"]))
    picked = []
    used_kinds = set()
    used_regions = set()
    pool = list(ordered)
    while len(picked) < 3 and pool:
        best_idx = None
        best_val = -1e9
        for i, c in enumerate(pool):
            if c["kind"] in used_kinds:
                continue
            red = 1.0 if c["region"] in used_regions else 0.0
            val = lam * c["score"] - (1.0 - lam) * 0.15 * red
            if val > best_val:
                best_val = val
                best_idx = i
        if best_idx is None:
            break
        chosen = pool.pop(best_idx)
        picked.append(chosen)
        used_kinds.add(chosen["kind"])
        used_regions.add(chosen["region"])
    return picked


def rank_surface(places, candidates, ask: dict, surface: str, surface_max: int = 10):
    """모든 지면이 공유하는 단일 rank() 함수."""
    seen = set()
    tally = Counter()
    cards = []
    for p, via in candidates:
        if p["id"] in seen:
            continue
        seen.add(p["id"])
        card, rejected = assess_place(p, ask, via)
        if card is not None:
            cards.append(card)
        else:
            tally[rejected] += 1

    if surface == "HOME_TOP3":
        cards = pick_top3_mmr(cards, lam=0.8)
    else:
        cards.sort(key=lambda c: (-c["score"], c["place_id"]))
        cards = cards[:surface_max]
    return cards, dict(tally)


def assemble_home_surfaces(places, ask: dict, recent_ids, saved_ids):
    """홈 다중 지면 조립 및 지면 간 중복 금지(TOP 3 → 최근 본 곳 → 저장한 곳 → 맥락 묶음)."""
    by_id = {p["id"]: p for p in places}
    rad_cands = [(p, "RADIUS") for p in places if p["sido"] == ask["sido"]]
    top3, tally_top3 = rank_surface(places, rad_cands, ask, "HOME_TOP3")
    shown = {c["place_id"] for c in top3}
    rails = [{"surface": "HOME_TOP3", "cards": top3, "tally": tally_top3}]

    for surf, ids, via in [
        ("HOME_RECENT", recent_ids[:20], "DEVICE_RECENT"),
        ("HOME_SAVED_NOW", saved_ids[:100], "DEVICE_SAVED"),
    ]:
        cands = [(by_id[i], via) for i in ids if i in by_id and i not in shown]
        cards, tl = rank_surface(places, cands, ask, surf)
        if cards:
            shown.update(c["place_id"] for c in cards)
            rails.append({"surface": surf, "cards": cards, "tally": tl})

    # 맥락 묶음: 비 와도 되는 실내 (3장 미만이면 숨김)
    rainy_ask = {**ask, "preset": "RAINY_DAY", "rainy": True}
    ctx_cands = [(p, "CONTEXT_PRESET") for p in places if p["sido"] == ask["sido"] and p["id"] not in shown]
    ctx_cards, ctx_tl = rank_surface(places, ctx_cands, rainy_ask, "HOME_CONTEXT")
    if len(ctx_cards) >= 3:
        shown.update(c["place_id"] for c in ctx_cards)
        rails.append({"surface": "HOME_CONTEXT", "cards": ctx_cards, "tally": ctx_tl})
    return rails


def char_bigrams(text: str):
    """cbf.rs::bigrams 와 동일 — 연속 알파뉴메릭 구간 내 인접 두 글자 쌍."""
    out = []
    prev = None
    for ch in (text or "").lower():
        if ch.isalnum():
            if prev is not None:
                out.append(prev + ch)
            prev = ch
        else:
            prev = None
    return out


def build_cbf_neighbors(places, k: int = NEIGHBORS_K):
    """cbf.rs::neighbors_with_terms 와 동일한 비트 결정적 선계산 이웃."""
    docs = sorted(places, key=lambda p: p["id"])
    n = float(len(docs))
    tfs = []
    df = Counter()
    for d in docs:
        tf = Counter(char_bigrams(f"{d['title']}\n{d.get('overview', '')}"))
        tfs.append(tf)
        for g in tf:
            df[g] += 1

    vocab = {}
    for g in sorted(df.keys()):
        idf = math.log(n / (1.0 + df[g]))
        if idf > 0.0:
            vocab[g] = (len(vocab), idf)

    vecs = []
    postings = [[] for _ in range(len(vocab))]
    for doc_pos, tf in enumerate(tfs):
        v = []
        for g in sorted(tf.keys()):
            if g in vocab:
                tid, idf = vocab[g]
                v.append((tid, (1.0 + math.log(tf[g])) * idf))
        norm = math.sqrt(sum(w * w for _, w in v))
        if norm > 0.0:
            v = [(tid, w / norm) for tid, w in v]
        vecs.append(v)
        for tid, w in v:
            postings[tid].append((doc_pos, w))

    neighbors = {}
    acc = [0.0] * len(docs)
    for a, da in enumerate(docs):
        for i in range(len(docs)):
            acc[i] = 0.0
        for tid, wa in vecs[a]:
            for b, wb in postings[tid]:
                acc[b] += wa * wb
        scored = []
        for b, db in enumerate(docs):
            if b == a:
                continue
            s = acc[b]
            if da["kind"] == db["kind"]:
                s += SAME_KIND_BONUS
            if da["category"] and da["category"] == db["category"]:
                s += SAME_CAT_BONUS
            if s > 0.0:
                scored.append((db["id"], round(s, 6)))
        scored.sort(key=lambda x: (-x[1], x[0]))
        neighbors[da["id"]] = scored[:k]
    return neighbors, len(vocab)
