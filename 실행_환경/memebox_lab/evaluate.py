"""10장 — 마트 오프라인 평가 (시간 분할).

기준일(until) 이전 로그로 마트를 만들고, 이후 7일 동안 장바구니에 담거나 구매한
'새' 상품을 맞혔는지 본다. 추천을 못 받은 유저도 분모에 넣는다 — 커버리지가
낮은 마트가 정밀도만 높게 보이는 착시를 막기 위해서다.

실행:  python -m memebox_lab.evaluate  [--until 2016-03-24]
"""
import argparse
import json
import os
import time
from collections import defaultdict

import duckdb
import numpy as np

from .cf import DataModel, item_based, item_similarity, user_based
from .gen_logs import DB
from .marts import build_all

K = 10


def purchase_clusters(con):
    """구매 클러스터 CF 는 윈도 없이 '연령대-성별' 키 하나에만 넣는다."""
    out = defaultdict(set)
    for mid, g, age in con.execute("SELECT mid, gender, age FROM users").fetchall():
        out[f"{age}-{g}"].add(mid)
    return out


def clusters(con):
    """성별·연령 클러스터. 남성은 M00 하나, 여성은 연령대 k 를 F(k-1)·F(k)·F(k+1) 에
    겹쳐 넣는다 — 경계 연령대가 이웃 클러스터의 추천도 받게 한다."""
    out = defaultdict(set)
    for mid, g, age in con.execute("SELECT mid, gender, age FROM users").fetchall():
        if g == "M":
            out["M00"].add(mid)
        else:
            for k in (age - 1, age, age + 1):
                if 1 <= k <= 11:
                    out[f"F{k:02d}"].add(mid)
    return out


def load(con, until):
    q = lambda s: con.execute(s).fetchall()
    cart = q(f"""SELECT userId, productId, SUM(itemCount) FROM cart_data
                 WHERE createdAt >= TIMESTAMP '{until}' - INTERVAL 31 DAY AND createdAt < TIMESTAMP '{until}'
                   AND state IN (1000, 3000) GROUP BY userId, productId""")
    # dataforcf.R 의 rate: 구매(한 달) 5 + 담기(7일, state=1000) 2.5 + 검색 클릭(7일) 0.1~2.5
    pur = q(f"""WITH p AS (SELECT DISTINCT userId u, productId i, 5.0 v FROM purchase
                           WHERE createdAt >= TIMESTAMP '{until}' - INTERVAL 31 DAY AND createdAt < TIMESTAMP '{until}'),
                c AS (SELECT DISTINCT userId u, productId i, 2.5 v FROM cart_data WHERE state = 1000
                           AND createdAt >= TIMESTAMP '{until}' - INTERVAL 7 DAY AND createdAt < TIMESTAMP '{until}'),
                k0 AS (SELECT mid u, id i, COUNT(*) n FROM segment WHERE cp = 'CLK' AND id >= 1
                           AND page IN ('search', 'searchHome')
                           AND ts >= TIMESTAMP '{until}' - INTERVAL 7 DAY AND ts < TIMESTAMP '{until}' GROUP BY 1, 2),
                k AS (SELECT u, i, round((n - min(n) OVER ()) / (max(n) OVER () - min(n) OVER ()) * 2.4 + 0.1, 1) v FROM k0)
             SELECT u, i, SUM(v) FROM (SELECT * FROM p UNION ALL SELECT * FROM c UNION ALL SELECT * FROM k)
             GROUP BY u, i""")
    clk = q(f"""SELECT mid, id, COUNT(*) FROM segment
                WHERE ts >= TIMESTAMP '{until}' - INTERVAL 7 DAY AND ts < TIMESTAMP '{until}'
                  AND lt = 'clk' AND page IN ('search', 'searchHome') GROUP BY mid, id""")
    seen = defaultdict(set)
    for u, i in q(f"""SELECT userId, productId FROM cart_data WHERE createdAt < TIMESTAMP '{until}'
                     UNION SELECT userId, productId FROM purchase WHERE createdAt < TIMESTAMP '{until}'"""):
        seen[u].add(i)
    test = defaultdict(set)
    for u, i in q(f"""SELECT userId, productId FROM cart_data
                      WHERE createdAt >= TIMESTAMP '{until}' AND createdAt < TIMESTAMP '{until}' + INTERVAL 7 DAY
                      UNION SELECT userId, productId FROM purchase
                      WHERE createdAt >= TIMESTAMP '{until}' AND createdAt < TIMESTAMP '{until}' + INTERVAL 7 DAY"""):
        if i not in seen[u]:
            test[u].add(i)
    return cart, pur, clk, seen, dict(test)


def score(recs, test):
    hit = rec = cov = 0.0
    for u, tgt in test.items():
        r = [i for i, _ in recs.get(u, [])][:K]
        cov += bool(r)
        h = len(tgt.intersection(r))
        hit += h > 0
        rec += h / len(tgt)
    n = len(test)
    return {"HR@10": hit / n, "R@10": rec / n, "커버리지": cov / n}


def cluster_cf(dm_triples, groups, fn, **kw):
    """클러스터마다 별도 DataModel·추천기 — 원본 Cart/PurchaseCluster*Mart.
    한 유저가 여러 클러스터에 속하면 결과를 앞에서부터 이어 붙인다."""
    out = defaultdict(list)
    for name in sorted(groups):
        mem = groups[name]
        t = [x for x in dm_triples if x[0] in mem]
        if len(t) < 2:
            continue
        recs, _ = fn(DataModel(t), **kw)
        for u, r in recs.items():
            have = {i for i, _ in out[u]}
            out[u] += [x for x in r if x[0] not in have]
    return out


def mart_recs(con, test_users, seen):
    """행동 집계 마트로 만든 추천 — 인기·관심 카테고리 인기·딜별 연관 딜."""
    pop = [r[0] for r in con.execute(f"""SELECT id FROM segment WHERE lt='clk' AND page='search'
              AND ts < (SELECT max(ts) FROM seg_w) GROUP BY id ORDER BY COUNT(*) DESC, id LIMIT 200""").fetchall()]
    pinfo = {r[0]: r[1:] for r in con.execute(
        "SELECT mid, recentDeals, interestCat2 FROM PersonalizationInfo").fetchall()}
    pcat = dict(con.execute("SELECT k, vals FROM popular_deal_by_category").fetchall())
    rdd = dict(con.execute("SELECT deal, related FROM RelatedDealByDealRecommendation").fetchall())
    out = {"인기(전체)": {}, "관심 카테고리 인기": {}, "최근 본 딜의 연관 딜": {}}
    for u in test_users:
        excl = seen.get(u, set())
        out["인기(전체)"][u] = [(i, 0) for i in pop if i not in excl][:K]
        recent, icat = pinfo.get(u, (None, None))
        if icat in pcat:
            out["관심 카테고리 인기"][u] = [(i, 0) for i in pcat[icat] if i not in excl][:K]
        if recent:
            lists = [rdd.get(d, []) for d in recent[:5]]
            merged, have = [], set(excl) | set(recent)
            for j in range(20):                          # 최근 딜 5개의 연관 목록을 라운드 로빈
                for lst in lists:
                    if j < len(lst) and lst[j] not in have:
                        have.add(lst[j]); merged.append((lst[j], 0))
            out["최근 본 딜의 연관 딜"][u] = merged[:K]
    return out


def main(until):
    t0 = time.time()
    con = duckdb.connect(DB)
    build_all(con, until, verbose=False)
    cart, pur, clk, seen, test = load(con, until)
    users = list(test)
    print(f"평가 유저 {len(users):,}명 · 정답 상품 {sum(len(v) for v in test.values()):,}개 "
          f"· 학습 장바구니 {len(cart):,}쌍 · 구매 rate {len(pur):,}쌍 · 검색 클릭 {len(clk):,}쌍")
    groups = clusters(con)
    results, stats, kept = {}, {}, {}

    for name, recs in mart_recs(con, users, seen).items():
        results[name] = score(recs, test)
        kept[name] = recs

    dmc, dmp, dms = DataModel(cart), DataModel(pur), DataModel(clk)
    runs = {
        "01001 장바구니 유저CF(피어슨≥0.8)": lambda: user_based(dmc, "pearson", 0.8, users=users),
        "01002 장바구니 아이템CF(비중심 코사인)": lambda: item_based(dmc, "cosine", users=users),
        "02001 구매(rate) 유저CF(타니모토≥0.5)": lambda: user_based(dmp, "tanimoto", 0.5, users=users),
        "02002 구매(rate) 아이템CF(타니모토)": lambda: item_based(dmp, "tanimoto", users=users),
        "검색 유저CF(피어슨≥0.2)": lambda: user_based(dms, "pearson", 0.2, users=users),
        "검색 아이템CF(비중심 코사인)": lambda: item_based(dms, "cosine", users=users),
        # 같은 데이터, Mahout 이 불리언 데이터에 권하는 조합
        "보정: 장바구니 아이템CF(LLR·유사도 합)": lambda: item_based(dmc, "llr", users=users, boolean=True),
        "보정: 검색 아이템CF(LLR·유사도 합)": lambda: item_based(dms, "llr", users=users, boolean=True),
    }
    for name, fn in runs.items():
        t = time.time()
        recs, st = fn()
        kept[name] = recs
        results[name] = score(recs, test)
        results[name]["초"] = round(time.time() - t, 1)
        stats[name] = st
    t = time.time()
    results["01003 장바구니 클러스터 유저CF"] = score(
        cluster_cf(cart, groups, user_based, sim="pearson", threshold=0.8), test)
    results["01004 장바구니 클러스터 아이템CF"] = score(
        cluster_cf(cart, groups, item_based, sim="cosine"), test)
    results["02003 구매 클러스터 유저CF"] = score(
        cluster_cf(pur, purchase_clusters(con), user_based, sim="tanimoto", threshold=0.5), test)

    # 프론트가 슬롯마다 타입을 골라 채우던 방식 — 소스를 순서대로 돌아가며 채우고 빈칸은 인기로
    order = ["최근 본 딜의 연관 딜", "보정: 장바구니 아이템CF(LLR·유사도 합)", "관심 카테고리 인기", "인기(전체)"]
    merged = {}
    for u in users:
        lists = [[i for i, _ in kept[o].get(u, [])] for o in order]
        out, have = [], set()
        for j in range(K):
            for lst in lists:
                if j < len(lst) and lst[j] not in have and len(out) < K:
                    have.add(lst[j]); out.append((lst[j], 0))
        merged[u] = out
    results["마트 병합(라운드 로빈)"] = score(merged, test)

    print(f"\n{'마트':<34}{'HR@10':>7}{'R@10':>7}{'커버리지':>9}")
    for k, v in results.items():
        pad = 34 - sum(2 if ord(c) > 0x2E80 else 1 for c in k) + len(k)
        print(f"{k:<{pad}}{v['HR@10']:>7.3f}{v['R@10']:>7.3f}{v['커버리지']:>9.3f}")
    print("\n추천기 진단 (n=요청 유저, 이웃 없음, 추정 불가, 10위 동점)")
    for k, st in stats.items():
        print(f"  {k}: {st}")
    print(f"\n총 {time.time() - t0:.0f}초")
    out = os.path.join(os.path.dirname(__file__), "..", "검증_근거", "10장_마트평가.json")
    with open(out, "w") as f:
        json.dump({"until": until, "results": results, "stats": stats}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default="2016-03-24")
    main(ap.parse_args().until)
