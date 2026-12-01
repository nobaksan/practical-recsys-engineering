# 실행_환경/memebox_lab/marts.py
CLICK = "page = 'search' AND lt = 'clk' AND cp = 'CLK'"

def window(con, until, days):
    con.execute(f"""CREATE OR REPLACE TEMP VIEW seg_w AS SELECT * FROM segment
                    WHERE ts >= TIMESTAMP '{until}' - INTERVAL {days} DAY AND ts < TIMESTAMP '{until}'""")

def popular_marts(con, top=20):
    q = {
        "popular_deal_by_brand": ("brdId", "id"),
        "popular_deal_by_category": ("cat", "id"),
        "popular_keyword_by_brand": ("brdId", "q"),
        "popular_keyword_by_category": ("cat", "q"),
        "popular_brand_by_keyword": ("q", "brdId"),
        "popular_category_by_keyword": ("q", "cat"),
    }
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
