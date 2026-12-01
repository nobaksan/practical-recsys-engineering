# 실행_환경/memebox_lab/marts.py
BAIT = ("100", "100원", "100원딜")

def personalization_info(con):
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
      base AS (SELECT DISTINCT mid FROM seg_w WHERE lt = 'imp')
      SELECT base.mid, recentDeals, recentCat2s, recentBrands, recentKeywords,
             interestKeyword, interestDeal, interestCat2, interestBrand
      FROM base LEFT JOIN recent USING (mid) LEFT JOIN kw USING (mid) LEFT JOIN top1 USING (mid)""")
