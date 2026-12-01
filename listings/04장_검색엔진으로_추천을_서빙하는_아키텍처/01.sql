-- recommendation-mart/sql.list.sql (핵심 발췌)
SELECT userId mid, recommendDeals deals, '01001' type FROM CartUserBasedMart        UNION ALL
SELECT userId mid, recommendDeals deals, '01002' type FROM CartItemBasedMart        UNION ALL
SELECT userId mid, recommendDeals deals, '01003' type FROM CartClusterUserBasedMart UNION ALL
SELECT userId mid, recommendDeals deals, '01004' type FROM CartClusterItemBasedMart UNION ALL
SELECT userId mid, productIds    deals, '02001' type FROM PurchaseUserBasedRecommendation        UNION ALL
SELECT userId mid, productIds    deals, '02002' type FROM PurchaseItemBasedRecommendation        UNION ALL
SELECT userId mid, productIds    deals, '02003' type FROM PurchaseClusterUserBasedRecommendation UNION ALL
SELECT userId mid, productIds    deals, '02004' type FROM PurchaseClusterItemBasedRecommendation
