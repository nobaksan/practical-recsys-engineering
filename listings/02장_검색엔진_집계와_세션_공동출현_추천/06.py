# 실행_환경/memebox_lab/marts.py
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
}
RELATED_DEAL_BY_DEAL = {
    "step1": """SELECT COUNT(*) cnt, deal, cat1 FROM UserRelatedKeywordWithDeal
                GROUP BY deal, cat1 ORDER BY cnt DESC, deal LIMIT 30000""",
    "step2": """SELECT sid FROM UserRelatedKeywordWithDeal WHERE deal = ? AND cat1 = ? GROUP BY sid""",
    "step3": """SELECT COUNT(*) cnt, deal FROM UserRelatedKeywordWithDeal
                WHERE sid IN (SELECT unnest(?)) AND deal <> ? AND cat1 = ?
                GROUP BY deal ORDER BY cnt DESC, deal LIMIT 20""",
}
