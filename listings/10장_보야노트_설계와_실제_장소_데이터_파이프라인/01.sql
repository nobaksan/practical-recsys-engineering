-- crates/collect/src/ledger.rs (단일 SQL 호출권 예약)
INSERT INTO api_ledger (kst_date, operation, call_count, updated_at)
VALUES ($1, $2, $3, now())
ON CONFLICT (kst_date, operation) DO UPDATE
   SET call_count = api_ledger.call_count + EXCLUDED.call_count,
       updated_at = now()
 WHERE api_ledger.call_count + EXCLUDED.call_count <= 950
RETURNING call_count;
