"""8장 — 뷰티 커머스 합성 로그 생성기.

미미박스 검색 로그(Elasticsearch segment-* 인덱스)와 장바구니·구매 테이블의 스키마를
그대로 따른다. 브랜드와 상품은 가상이고, 행동은 다음 규칙으로 만든다.

- 유저는 성별·연령대에 따라 선호 소분류(cat3)가 다르다 (클러스터 CF 가 잡을 신호)
- 세션 = 검색어 하나 이상 → 노출 → 클릭 → 일부 장바구니 → 일부 구매
- 같이 쓰는 제품(클렌저→토너→크림, 틴트→립밤)은 같은 세션에서 이어 검색된다 (공동출현 신호)
- 브랜드 충성: 좋아하는 브랜드 상품을 더 누른다 (브랜드 축 마트의 신호)

실행:  python -m memebox_lab.gen_logs  [--users 12000] [--days 30] [--seed 7]
출력:  memebox.duckdb  (테이블 category, deal, users, segment, cart_data, purchase)
"""
import argparse
import datetime as dt
import os

import duckdb
import numpy as np

DB = os.path.join(os.path.dirname(__file__), "memebox.duckdb")
T0 = dt.datetime(2016, 3, 1)

# (cat1 id, 이름) → [(cat2 id, 이름, [cat3 이름 ...])]
TREE = {
    (191, "스킨케어"): [(301, "클렌징", ["폼클렌저", "클렌징오일", "클렌징워터"]),
                      (302, "토너", ["토너", "토너패드"]),
                      (303, "에센스", ["세럼", "앰플"]),
                      (304, "크림", ["수분크림", "아이크림", "올인원"]),
                      (305, "선케어", ["선크림", "선스틱"]),
                      (306, "마스크팩", ["시트마스크", "워시오프팩"])],
    (189, "메이크업"): [(344, "베이스", ["쿠션", "파운데이션", "프라이머"]),
                      (345, "립", ["틴트", "립스틱", "립밤"]),
                      (346, "아이", ["아이섀도", "마스카라", "아이라이너"]),
                      (347, "치크", ["블러셔", "하이라이터"])],
    (190, "바디케어"): [(361, "바디", ["바디워시", "바디로션", "핸드크림"])],
    (192, "헤어케어"): [(371, "헤어", ["샴푸", "트리트먼트", "헤어오일"])],
    (193, "향수"): [(381, "향수", ["향수", "바디미스트"])],
}
# 같은 세션에서 이어 찾는 짝 (루틴·세트 구매)
COMPLEMENT = {"폼클렌저": ["토너", "클렌징오일"], "클렌징오일": ["폼클렌저"], "토너": ["세럼", "수분크림", "토너패드"],
              "세럼": ["앰플", "수분크림"], "앰플": ["세럼", "아이크림"], "수분크림": ["아이크림", "토너"],
              "틴트": ["립밤", "립스틱"], "립스틱": ["틴트"], "립밤": ["틴트"], "쿠션": ["프라이머", "파운데이션"],
              "파운데이션": ["프라이머"], "아이섀도": ["마스카라", "아이라이너"], "마스카라": ["아이라이너"],
              "선크림": ["선스틱", "쿠션"], "샴푸": ["트리트먼트"], "트리트먼트": ["헤어오일"],
              "바디워시": ["바디로션"], "올인원": ["선크림", "샴푸"], "시트마스크": ["워시오프팩"]}
# 검색어 변형 — 같은 소분류를 다른 말로 찾는다
SYNONYM = {"폼클렌저": ["클렌징폼"], "토너": ["스킨"], "수분크림": ["보습크림"], "선크림": ["썬크림", "자외선차단제"],
           "틴트": ["립틴트"], "쿠션": ["쿠션팩트"], "시트마스크": ["마스크팩"], "올인원": ["남자올인원"]}
# 연령대(1=10대 … 11=60대 이상)·성별에 따른 선호 소분류 가중
YOUNG = ["틴트", "쿠션", "아이섀도", "립밤", "선크림", "시트마스크", "블러셔", "토너패드", "마스카라"]
MIDDLE = ["세럼", "수분크림", "선크림", "쿠션", "토너", "폼클렌저", "앰플", "파운데이션", "샴푸"]
SENIOR = ["아이크림", "앰플", "수분크림", "세럼", "파운데이션", "토너", "트리트먼트", "핸드크림"]
MALE = ["올인원", "폼클렌저", "선크림", "샴푸", "선스틱", "향수", "바디워시"]
BRANDS = ["라온뷰티", "미소랩", "온새", "다솜코스", "하루담", "결살롱", "숲결", "아토리", "빛나래", "모아뷰",
          "이음", "새벽정원", "단비", "나린", "보듬", "가온", "슬기화장", "여울", "늘봄", "해솔",
          "차오름", "보라빛", "시월", "도담", "포근", "윤슬", "그린결", "마루", "봄비", "한결"]
ADJ = ["촉촉", "산뜻", "진정", "수분", "비타", "시카", "히알루론", "어성초", "녹차", "로즈", "벨벳", "글로우"]
BAIT = ["100원딜", "100원", "100"]


def build_catalog(rng, n_deals):
    cats, cat3s = [], []
    for (c1, n1), subs in TREE.items():
        cats.append((c1, n1, 1, None))
        for c2, n2, leaves in subs:
            cats.append((c2, n2, 2, c1))
            for leaf in leaves:
                cid = 1000 + len(cat3s)
                cats.append((cid, leaf, 3, c2))
                cat3s.append((cid, leaf, c2, c1))
    # 브랜드마다 주력 대분류 1~2개와 가격대
    brand_c1 = {b: rng.choice([c for c, _ in TREE], size=rng.integers(1, 3), replace=False).tolist()
                for b in BRANDS}
    deals = []
    for d in range(n_deals):
        b = int(rng.integers(len(BRANDS)))
        pool = [c for c in cat3s if c[3] in brand_c1[BRANDS[b]]]
        c3 = pool[rng.integers(len(pool))]
        name = f"{BRANDS[b]} {ADJ[rng.integers(len(ADJ))]} {c3[1]}"
        price = int(rng.choice([5900, 9900, 12900, 15900, 19900, 24900, 32000]))
        deals.append((10000 + d, name, b + 1, BRANDS[b], c3[3], c3[2], c3[0], price))
    return cats, cat3s, deals


def user_prefs(rng, gender, age, cat3s):
    names = [c[1] for c in cat3s]
    w = np.full(len(names), 0.2)
    base = MALE if gender == "M" else (YOUNG if age <= 3 else MIDDLE if age <= 6 else SENIOR)
    for n in base:
        w[names.index(n)] += 3.0
    w = w * rng.gamma(1.0, 1.0, len(w))           # 개인차
    k = int(rng.integers(2, 5))
    fav = rng.choice(len(names), size=k, replace=False, p=w / w.sum())
    return [int(f) for f in fav]


def generate(n_users=12000, days=30, n_deals=1500, seed=7):
    rng = np.random.default_rng(seed)
    cats, cat3s, deals = build_catalog(rng, n_deals)
    deal_arr = np.array([d[0] for d in deals])
    deal_cat3 = np.array([d[6] for d in deals])
    deal_brand = np.array([d[2] for d in deals])
    pop = rng.zipf(1.6, len(deals)).clip(1, 400).astype(float)   # 롱테일 인기도
    by_cat3 = {c[0]: np.where(deal_cat3 == c[0])[0] for c in cat3s}
    name2c3 = {c[1]: c for c in cat3s}

    users, seg, carts, orders = [], [], [], []
    sid_seq = cart_seq = order_seq = 0
    for u in range(n_users):
        mid = 500000 + u
        gender = "M" if rng.random() < 0.12 else "F"
        age = int(np.clip(rng.normal(4.2, 1.9), 1, 11).round())
        users.append((mid, gender, age))
        fav = user_prefs(rng, gender, age, cat3s)
        fav_brand = set(rng.choice(len(BRANDS), size=rng.integers(1, 4), replace=False) + 1)
        n_sess = int(rng.geometric(0.28))
        for _ in range(n_sess):
            sid_seq += 1
            sid = f"s{sid_seq:07d}"
            t = T0 + dt.timedelta(days=float(rng.uniform(0, days)))
            seg.append((t, mid, sid, "searchHome", "imp", None, None, None, None, None, None, None, 0))
            c3 = cat3s[fav[rng.integers(len(fav))]] if rng.random() < 0.85 else cat3s[rng.integers(len(cat3s))]
            chain = [c3]
            if c3[1] in COMPLEMENT and rng.random() < 0.45:
                chain.append(name2c3[COMPLEMENT[c3[1]][rng.integers(len(COMPLEMENT[c3[1]]))]])
            if rng.random() < 0.02:                       # 미끼 검색어 — 개인화에서 걸러야 한다
                seg.append((t, mid, sid, "search", "imp", None, BAIT[rng.integers(3)], None, None, None, None, None, 3))
            in_cart = []
            for c in chain:
                t += dt.timedelta(seconds=int(rng.integers(20, 240)))
                r = rng.random()
                if r < 0.55:
                    q = c[1]
                elif r < 0.75 and c[1] in SYNONYM:
                    q = SYNONYM[c[1]][rng.integers(len(SYNONYM[c[1]]))]
                else:
                    b = list(fav_brand)[rng.integers(len(fav_brand))]
                    q = f"{BRANDS[b - 1]} {c[1]}"
                pool = by_cat3[c[0]]
                if pool.size == 0:
                    seg.append((t, mid, sid, "search", "imp", None, q, None, None, None, None, None, 0))
                    continue
                w = pop[pool] * np.where(np.isin(deal_brand[pool], list(fav_brand)), 4.0, 1.0)
                if q.split()[0] in BRANDS:                # 브랜드 검색어면 그 브랜드 상품만 노출
                    bw = deal_brand[pool] == BRANDS.index(q.split()[0]) + 1
                    w = np.where(bw, w * 20, w)
                p = w / w.sum()
                shown = rng.choice(pool, size=min(8, pool.size), replace=False, p=p)
                for d in shown:
                    seg.append((t, mid, sid, "search", "imp", None, q, int(deal_arr[d]), int(deals[d][4]),
                                int(deals[d][5]), int(deals[d][6]), int(deals[d][2]), int(pool.size)))
                n_clk = int(rng.integers(1, min(4, len(shown)) + 1))
                ps = p[np.searchsorted(pool, shown)]          # pool 은 오름차순 인덱스
                clicked = rng.choice(shown, size=n_clk, replace=False, p=ps / ps.sum())
                for d in clicked:
                    t += dt.timedelta(seconds=int(rng.integers(5, 90)))
                    seg.append((t, mid, sid, "search", "clk", "CLK", q, int(deal_arr[d]), int(deals[d][4]),
                                int(deals[d][5]), int(deals[d][6]), int(deals[d][2]), int(pool.size)))
                    if rng.random() < 0.22:
                        cart_seq += 1
                        qty = int(rng.choice([1, 1, 1, 1, 2, 3]))
                        state = int(rng.choice([1000, 1000, 3000, 2000], p=[0.5, 0.2, 0.15, 0.15]))
                        carts.append((cart_seq, f"c{sid}", mid, int(deal_arr[d]), qty, state, t))
                        in_cart.append((d, qty))
            for d, qty in in_cart:
                if rng.random() < 0.45:
                    order_seq += 1
                    orders.append((order_seq, mid, int(deal_arr[d]), qty, t + dt.timedelta(minutes=5)))
    return cats, deals, users, seg, carts, orders


def save(cats, deals, users, seg, carts, orders, path=DB):
    import pandas as pd
    if os.path.exists(path):
        os.remove(path)
    frames = {
        "category": pd.DataFrame(cats, columns=["id", "name", "level", "parent"]),
        "deal": pd.DataFrame(deals, columns=["id", "name", "brdId", "brand", "cat1", "cat2", "cat3", "price"]),
        "users": pd.DataFrame(users, columns=["mid", "gender", "age"]),
        "segment": pd.DataFrame(seg, columns=["ts", "mid", "sid", "page", "lt", "cp", "q", "id",
                                              "cat1", "cat2", "cat3", "brdId", "tc"]),
        "cart_data": pd.DataFrame(carts, columns=["id", "cartId", "userId", "productId", "itemCount",
                                                  "state", "createdAt"]),
        "purchase": pd.DataFrame(orders, columns=["orderId", "userId", "productId", "qty", "createdAt"]),
    }
    con = duckdb.connect(path)
    for name, df in frames.items():
        for c in ("id", "cat1", "cat2", "cat3", "brdId", "parent"):   # 결측 있는 정수 열
            if c in df and df[c].isna().any():
                df[c] = df[c].astype("Int64")
        con.register("df_", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM df_")
        con.unregister("df_")
    con.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=12000)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = generate(a.users, a.days, seed=a.seed)
    save(*out)
    con = duckdb.connect(DB, read_only=True)
    for t in ("category", "deal", "users", "segment", "cart_data", "purchase"):
        print(f"{t:10s} {con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:>9,}")
