"""9장 — 행동 집계 마트.

미미박스 mes-batch-analysis 의 마트를 DuckDB 로 다시 만든다. 원본은 Elasticsearch
terms 집계와 MySQL 의 3단계 SQL 이었다. 여기서도 단계별 SQL 을 그대로 두고
키워드·딜마다 반복 실행한다 — 원본 BO 가 그렇게 돌았다.

실행:  python -m memebox_lab.marts  [--until 2016-03-24]
"""
import argparse
import json
import time

import duckdb

from .gen_logs import DB

# 클릭 로그만: lt=clk, cp=CLK, page=search  (원본 공통 필터)
CLICK = "page = 'search' AND lt = 'clk' AND cp = 'CLK'"


def window(con, until, days):
    """수집 창: until 이전 days 일. 신호마다 창이 다르다(인기 1일·개인화 14일·CF 7일)."""
    con.execute(f"""CREATE OR REPLACE TEMP VIEW seg_w AS SELECT * FROM segment
                    WHERE ts >= TIMESTAMP '{until}' - INTERVAL {days} DAY AND ts < TIMESTAMP '{until}'""")


# ---------------------------------------------------------------- 인기 마트 6종
def popular_marts(con, top=20):
    """ES terms 중첩 집계를 GROUP BY + 순위 창 함수로."""
    q = {
        "popular_deal_by_brand": ("brdId", "id"),
        "popular_deal_by_category": ("cat", "id"),
        "popular_keyword_by_brand": ("brdId", "q"),
        "popular_keyword_by_category": ("cat", "q"),
        "popular_brand_by_keyword": ("q", "brdId"),
        "popular_category_by_keyword": ("q", "cat"),
    }
    # 카테고리 축은 cat1·cat2·cat3 을 한 열로 펼친다 (원본은 단계마다 별도 집계)
    con.execute(f"""CREATE OR REPLACE TEMP VIEW clk AS
        SELECT mid, sid, q, id, brdId, cat1 AS cat FROM seg_w WHERE {CLICK}
        UNION ALL SELECT mid, sid, q, id, brdId, cat2 FROM seg_w WHERE {CLICK}
        UNION ALL SELECT mid, sid, q, id, brdId, cat3 FROM seg_w WHERE {CLICK}""")
    for name, (key, val) in q.items():
        src = "clk" if "cat" in (key, val) else f"(SELECT * FROM seg_w WHERE {CLICK})"
        con.execute(f"""CREATE OR REPLACE TABLE {name} AS
            SELECT {key} AS k, list({val} ORDER BY cnt DESC, {val}) AS vals FROM (
              SELECT {key}, {val}, COUNT(*) cnt,
                     ROW_NUMBER() OVER (PARTITION BY {key} ORDER BY COUNT(*) DESC, {val}) rn
              FROM {src} WHERE {key} IS NOT NULL AND {val} IS NOT NULL
              GROUP BY {key}, {val}) WHERE rn <= {top} GROUP BY {key}""")


# ---------------------------------------------------------------- 세션 공동출현 원료
def user_related_keyword_with_deal(con):
    """sid > q(10) > id(10) > cat 중첩 집계 = '같은 세션에서 검색한 키워드와 클릭한 딜'.
    keywordCount = 세션 안 키워드 빈도, dealCount = 그 키워드로 클릭한 딜 빈도."""
    con.execute(f"""CREATE OR REPLACE TABLE UserRelatedKeywordWithDeal AS
      WITH kq AS (SELECT sid, q, COUNT(*) keywordCount,
                         ROW_NUMBER() OVER (PARTITION BY sid ORDER BY COUNT(*) DESC, q) rq
                  FROM seg_w WHERE page='search' AND id IS NOT NULL AND sid IS NOT NULL
                       AND q IS NOT NULL AND lt='clk' GROUP BY sid, q),
           kd AS (SELECT sid, q, id, any_value(cat1) cat1, any_value(cat2) cat2, any_value(cat3) cat3,
                         COUNT(*) dealCount,
                         ROW_NUMBER() OVER (PARTITION BY sid, q ORDER BY COUNT(*) DESC, id) rd
                  FROM seg_w WHERE page='search' AND id IS NOT NULL AND lt='clk' GROUP BY sid, q, id)
      SELECT kq.sid, kq.q AS keyword, keywordCount, kd.id AS deal, dealCount, cat1, cat2, cat3
      FROM kq JOIN kd USING (sid, q) WHERE rq <= 10 AND rd <= 10
            AND kq.q <> 'undefined'""")


# ---------------------------------------------------------------- 연관 3종 (원본 단계 SQL)
RELATED_KEYWORD = {
    "step1": """SELECT SUM(keywordCount) cnt, keyword FROM UserRelatedKeywordWithDeal
                GROUP BY keyword ORDER BY cnt DESC, keyword LIMIT 30000""",
    "step2": """SELECT COUNT(*) cnt, r1.cat2, r1.cat3 FROM (
                  SELECT SUM(dealCount) cnt, deal, cat2, cat3 FROM UserRelatedKeywordWithDeal
                  WHERE keyword = ? GROUP BY deal, cat2, cat3) r1
                GROUP BY r1.cat2, r1.cat3 ORDER BY cnt DESC, r1.cat3 LIMIT 3""",
    "step3_1": """SELECT SUM(keywordCount) cnt, keyword FROM UserRelatedKeywordWithDeal
                  WHERE cat3 IN (SELECT unnest(?)) AND keyword <> ?
                  GROUP BY keyword ORDER BY cnt DESC, keyword LIMIT 20""",
    "step3_2": """SELECT SUM(keywordCount) cnt, keyword FROM UserRelatedKeywordWithDeal
                  WHERE cat2 IN (SELECT unnest(?)) AND keyword <> ?
                  GROUP BY keyword ORDER BY cnt DESC, keyword LIMIT 20""",
}
RELATED_DEAL_BY_KEYWORD = {
    "step2": """SELECT sid FROM (SELECT COUNT(*) cnt, sid FROM UserRelatedKeywordWithDeal
                WHERE keyword = ? GROUP BY sid ORDER BY cnt DESC, sid) LIMIT 100""",
    "step3": """SELECT COUNT(*) cnt, deal FROM UserRelatedKeywordWithDeal
                WHERE sid IN (SELECT unnest(?)) AND keyword = ?
                GROUP BY deal ORDER BY cnt DESC, deal LIMIT 20""",
}
RELATED_DEAL_BY_DEAL = {
    "step1": """SELECT COUNT(*) cnt, deal, cat1 FROM UserRelatedKeywordWithDeal
                GROUP BY deal, cat1 ORDER BY cnt DESC, deal LIMIT 30000""",
    "step2": """SELECT sid FROM UserRelatedKeywordWithDeal WHERE deal = ? AND cat1 = ? GROUP BY sid""",
    "step3": """SELECT COUNT(*) cnt, deal FROM UserRelatedKeywordWithDeal
                WHERE sid IN (SELECT unnest(?)) AND deal <> ? AND cat1 = ?
                GROUP BY deal ORDER BY cnt DESC, deal LIMIT 20""",
}


def related_marts(con):
    rk, rdk, rdd = [], [], []
    for _, kw in con.execute(RELATED_KEYWORD["step1"]).fetchall():
        cats = con.execute(RELATED_KEYWORD["step2"], [kw]).fetchall()
        c3 = [c[2] for c in cats if c[2] is not None]
        if c3:
            rel = con.execute(RELATED_KEYWORD["step3_1"], [c3, kw]).fetchall()
        else:
            rel = con.execute(RELATED_KEYWORD["step3_2"], [[c[1] for c in cats], kw]).fetchall()
        rk.append((kw, [r[1] for r in rel]))
        sids = [r[0] for r in con.execute(RELATED_DEAL_BY_KEYWORD["step2"], [kw]).fetchall()]
        deals = con.execute(RELATED_DEAL_BY_KEYWORD["step3"], [sids, kw]).fetchall()
        rdk.append((kw, [d[1] for d in deals]))
    for _, deal, cat1 in con.execute(RELATED_DEAL_BY_DEAL["step1"]).fetchall():
        sids = [r[0] for r in con.execute(RELATED_DEAL_BY_DEAL["step2"], [deal, cat1]).fetchall()]
        rel = con.execute(RELATED_DEAL_BY_DEAL["step3"], [sids, deal, cat1]).fetchall()
        rdd.append((deal, [r[1] for r in rel]))
    for name, rows, key in (("RelatedKeywordRecommendation", rk, "keyword VARCHAR"),
                            ("RelatedDealByKeywordRecommendation", rdk, "keyword VARCHAR"),
                            ("RelatedDealByDealRecommendation", rdd, "deal INT")):
        typ = "VARCHAR[]" if name == "RelatedKeywordRecommendation" else "INT[]"
        con.execute(f"CREATE OR REPLACE TABLE {name}({key}, related {typ})")
        con.executemany(f"INSERT INTO {name} VALUES (?, ?)", rows)
    return len(rk), len(rdd)


# ---------------------------------------------------------------- 개인화 마트 (최근 축·관심 축)
BAIT = ("100", "100원", "100원딜")


def personalization_info(con):
    """AbstractPersonalizationInfo 2~8단계. 동점은 값이 작은 쪽을 골라 매번 같은 결과를 낸다. 1단계(CF)는 cf.py 가 맡는다.
    최근 축: 최근 클릭 딜 40·키워드 20 / 관심 축: 가장 많이 본 딜·키워드·카테고리·브랜드 1개씩."""
    con.execute(f"""CREATE OR REPLACE TABLE PersonalizationInfo AS
      WITH c AS (SELECT * FROM seg_w WHERE page IN ('search', 'searchHome') AND lt = 'clk'),
      recent AS (SELECT mid, list(id ORDER BY ts DESC, id)[1:40] recentDeals,
                        list(DISTINCT cat2 ORDER BY cat2) recentCat2s, list(DISTINCT brdId ORDER BY brdId) recentBrands
                 FROM c GROUP BY mid),
      kw AS (SELECT mid, list(q ORDER BY n DESC, q)[1:20] recentKeywords FROM
               (SELECT mid, q, COUNT(*) n FROM seg_w WHERE page='search' AND q IS NOT NULL AND tc >= 1
                GROUP BY mid, q) GROUP BY mid),
      top1 AS (SELECT mid,
          first(q ORDER BY n DESC, q) FILTER (WHERE k = 'q')        AS interestKeyword,
          first(id ORDER BY n DESC, id) FILTER (WHERE k = 'id')      AS interestDeal,
          first(cat2 ORDER BY n DESC, cat2) FILTER (WHERE k = 'cat2')  AS interestCat2,
          first(brdId ORDER BY n DESC, brdId) FILTER (WHERE k = 'brd')  AS interestBrand
        FROM (SELECT mid, 'q' k, q, NULL::INT id, NULL::INT cat2, NULL::INT brdId, COUNT(*) n FROM seg_w
                WHERE page='search' AND q IS NOT NULL AND q NOT IN {BAIT} GROUP BY mid, q
              UNION ALL SELECT mid, 'id', NULL, id, NULL, NULL, COUNT(*) FROM c GROUP BY mid, id
              UNION ALL SELECT mid, 'cat2', NULL, NULL, cat2, NULL, COUNT(*) FROM c GROUP BY mid, cat2
              UNION ALL SELECT mid, 'brd', NULL, NULL, NULL, brdId, COUNT(*) FROM c GROUP BY mid, brdId)
        GROUP BY mid),
      base AS (SELECT DISTINCT mid FROM seg_w WHERE lt = 'imp')       -- PersonalizationBaseData
      SELECT base.mid, recentDeals, recentCat2s, recentBrands, recentKeywords,
             interestKeyword, interestDeal, interestCat2, interestBrand
      FROM base LEFT JOIN recent USING (mid) LEFT JOIN kw USING (mid) LEFT JOIN top1 USING (mid)""")


def build_all(con, until, verbose=True):
    t = time.time()
    window(con, until, 1)
    popular_marts(con)                      # 인기: 최근 1일 (원본 collectorPeriod)
    t_pop = time.time() - t
    window(con, until, 7)
    user_related_keyword_with_deal(con)     # 연관: 전일치 원료를 쌓아 쓰던 것을 7일로
    n_kw, n_deal = related_marts(con)
    t_rel = time.time() - t - t_pop
    window(con, until, 14)
    personalization_info(con)               # 개인화: 14일
    if verbose:
        print(f"인기 마트 6종 {t_pop:.1f}s · 연관 마트 키워드 {n_kw}개·딜 {n_deal}개 {t_rel:.1f}s · "
              f"개인화 {con.execute('SELECT COUNT(*) FROM PersonalizationInfo').fetchone()[0]:,}명")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default="2016-03-24")
    a = ap.parse_args()
    con = duckdb.connect(DB)
    build_all(con, a.until)
    name = dict(con.execute("SELECT id, name FROM deal").fetchall())
    for kw in ("틴트", "수분크림", "올인원"):
        r = con.execute("SELECT related FROM RelatedKeywordRecommendation WHERE keyword=?", [kw]).fetchone()
        print(f"연관 검색어[{kw}] → {r[0][:8] if r else None}")
    r = con.execute("""SELECT d.name, r.related FROM RelatedDealByDealRecommendation r JOIN deal d ON d.id=r.deal
                       ORDER BY len(r.related) DESC LIMIT 1""").fetchone()
    print(f"딜별 연관 딜[{r[0]}] → {[name[x] for x in r[1][:5]]}")
    r = con.execute("SELECT * FROM PersonalizationInfo WHERE interestKeyword IS NOT NULL LIMIT 1").fetchone()
    print("개인화 예:", json.dumps(dict(zip([d[0] for d in con.description], r)), ensure_ascii=False, default=str)[:400])
