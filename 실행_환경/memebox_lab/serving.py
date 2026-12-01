"""11장 — 마트 서빙: 페처 → NDJSON → 별칭 교체 색인 → 검색홈 슬롯 조립 → 자동완성.

원본의 흐름:  MySQL 마트 → (fetcher) NDJSON → S3 → (indexer) 새 ES 인덱스 → alias 교체 → 프론트 조회
여기서는 S3 와 Elasticsearch 를 파일과 메모리 사전으로 대신한다. 순서와 규칙은 원본 그대로다.

실행:  python -m memebox_lab.serving            (배치 1회 + 데모 출력)
       uvicorn memebox_lab.serving:app --port 8898
"""
import json
import os
import threading
import time
from collections import defaultdict

import duckdb

from . import hangul
from .cf import DataModel, item_based, user_based
from .evaluate import clusters, cluster_cf, load, purchase_clusters
from .gen_logs import DB
from .marts import build_all

UNTIL = "2016-03-24"
OUT = os.path.join(os.path.dirname(__file__), "out")


# ------------------------------------------------------------------ 1. CF 마트 8종 적재
def build_cf_marts(con, until=UNTIL):
    """Cart*/Purchase* 마트. 원본은 추천 결과를 HashSet 에 담아 저장해 점수 순서가 사라졌다 —
    여기서도 순서를 버리고 상품 번호 순으로 저장해 그 사정을 재현한다."""
    cart, pur, _, _, _ = load(con, until)
    g = clusters(con)
    dmc, dmp = DataModel(cart), DataModel(pur)
    marts = {
        "01001": user_based(dmc, "pearson", 0.8)[0],
        "01002": item_based(dmc, "cosine")[0],
        "01003": cluster_cf(cart, g, user_based, sim="pearson", threshold=0.8),
        "01004": cluster_cf(cart, g, item_based, sim="cosine"),
        "02001": user_based(dmp, "tanimoto", 0.5)[0],
        "02002": item_based(dmp, "tanimoto")[0],
        "02003": cluster_cf(pur, purchase_clusters(con), user_based, sim="tanimoto", threshold=0.5),
        "02004": cluster_cf(pur, purchase_clusters(con), item_based, sim="tanimoto"),
    }
    rows = [(int(u), sorted({int(i) for i, _ in r}), t) for t, m in marts.items() for u, r in m.items() if r]
    con.execute("CREATE OR REPLACE TABLE RecommendationMart(mid INT, deals INT[], type VARCHAR)")
    con.executemany("INSERT INTO RecommendationMart VALUES (?, ?, ?)", rows)
    return len(rows)


# ------------------------------------------------------------------ 2. 페처: 마트 → NDJSON
FETCH_SQL = {
    "recommendation_mart": "SELECT mid, deals, type FROM RecommendationMart ORDER BY mid, type",
    "pnr_user_based": "SELECT * FROM PersonalizationInfo",
    "related_deal_by_deal": "SELECT deal, related FROM RelatedDealByDealRecommendation",
    "related_deal_by_keyword": "SELECT keyword, related FROM RelatedDealByKeywordRecommendation",
}
# 운영자가 넣는 덮어쓰기 — (딜, 연관 딜 목록, 시작, 끝, 사용 여부)
BOOSTING = [(10741, [10022, 10400, 11002], "2016-03-20", "2016-04-30", 1)]


def fetch(con, service, now="2016-03-24"):
    """원본 fetcher 는 계산을 하지 않는다. 마트를 읽어 한 줄에 문서 하나씩 쓴다.
    related_deal_by_deal 은 부스팅 대상 딜의 행을 건너뛰고 운영자 목록으로 통째로 바꾼다."""
    os.makedirs(OUT, exist_ok=True)
    cur = con.execute(FETCH_SQL[service])
    cols = [d[0] for d in cur.description]
    boost = {d: lst for d, lst, s, e, on in BOOSTING if on and s <= now <= e}
    path = os.path.join(OUT, f"{service}.ndjson")
    n = 0
    with open(path, "w") as f:
        for row in cur.fetchall():
            doc = dict(zip(cols, row))
            if service == "related_deal_by_deal" and doc["deal"] in boost:
                continue
            f.write(json.dumps(doc, ensure_ascii=False, default=str) + "\n"); n += 1
        if service == "related_deal_by_deal":
            for d, lst in boost.items():
                f.write(json.dumps({"deal": d, "related": lst, "boosted": True}) + "\n"); n += 1
    return path, n


# ------------------------------------------------------------------ 3. 색인과 별칭 교체
class IndexStore:
    """Elasticsearch 의 인덱스·별칭을 흉내 낸다. 조회는 언제나 별칭으로만 한다."""

    def __init__(self, max_index_count=2):
        self.indices, self.aliases = {}, {}
        self.lock = threading.Lock()
        self.max_index_count = max_index_count

    def bulk_index(self, service, path, key, delay=0.0):
        """새 인덱스 <service>-<시각> 을 처음부터 채운다. 서빙 중인 인덱스는 건드리지 않는다."""
        name = f"{service}-{time.strftime('%Y%m%d%H%M%S')}-{len(self.indices)}"
        docs = {}
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                docs.setdefault(d[key], []).append(d)
                time.sleep(delay)
        self.indices[name] = docs
        return name

    def swap_alias(self, alias, new):
        """REMOVE(옛 인덱스 이름을 명시) → ADD 를 한 요청에 묶는다. 원본은 ADD 뒤에 와일드카드
        REMOVE 를 보내 방금 붙인 별칭까지 떨어질 위험이 있었다."""
        with self.lock:
            old = self.aliases.get(alias)
            self.aliases[alias] = new
        keep = sorted([n for n in self.indices if n.startswith(alias + "-")], reverse=True)
        for n in keep[self.max_index_count:]:
            if n != new:
                del self.indices[n]
        return old

    def swap_alias_original(self, alias, new):
        """원본 changeAlias 순서: ADD(새 → alias) 다음 REMOVE(<service>-* → alias).
        동작을 차례로 적용하면 와일드카드가 새 인덱스에도 맞아 별칭이 사라진다."""
        with self.lock:
            self.aliases[alias] = new                                   # ADD
            if self.aliases.get(alias, "").startswith(alias + "-"):    # REMOVE <alias>-*
                del self.aliases[alias]

    def get(self, alias, key):
        with self.lock:
            idx = self.indices.get(self.aliases.get(alias), {})
        return idx.get(key, [])


# ------------------------------------------------------------------ 4. 검색홈 슬롯 조립
class Front:
    TITLES = {"historyDeals": "내가 검색해서 본 상품", "searchBase": "검색해서 본 상품 연관 추천",
              "orderBase": "구매한 상품 연관 추천", "basketBase": "장바구니 상품 연관 추천"}

    def __init__(self, store, on_sale, ttl=300):
        self.store, self.on_sale, self.ttl = store, on_sale, ttl
        self.cache = {}

    def mart_slots(self, mid):
        rows = sorted(self.store.get("recommendation_mart", mid), key=lambda r: r["type"])
        slots = {"basketBase": [], "orderBase": []}
        for row in rows:
            bucket = slots["basketBase" if row["type"].startswith("01") else "orderBase"]
            shown = 0
            for d in row["deals"]:
                if shown > 4:                                   # 마트 유형마다 최대 5개
                    break
                if d in [x["deal"] for x in bucket] or d not in self.on_sale:
                    continue
                bucket.append({"deal": d, "type": row["type"]}); shown += 1   # 출처 꼬리표
        return slots

    def search_slots(self, mid):
        info = (self.store.get("pnr_user_based", mid) or [{}])[0]
        recent = [d for d in (info.get("recentDeals") or []) if d in self.on_sale]
        kw = info.get("interestKeyword")
        kw_deals = (self.store.get("related_deal_by_keyword", kw) or [{}])[0].get("related", []) if kw else []
        # 원본 searchBase = CF 추천(recomDeals) + 관심 검색어 연관 딜. 여기서는 recomDeals 자리를
        # 최근 본 딜의 연관 딜로 채운다(10장의 '보정' 이전 CF 는 커버리지가 낮다).
        rel = []
        for d in recent[:5]:
            for r in (self.store.get("related_deal_by_deal", d) or [{}])[0].get("related", []):
                if r not in rel and r not in recent and r in self.on_sale:
                    rel.append(r)
        fill = [d for d in kw_deals if d not in rel and d in self.on_sale]
        return {"historyDeals": recent[:10], "searchBase": (rel[:10] + fill)[:20]}

    def recommend(self, mid):
        if mid is None:                                        # 비회원: 개인화 슬롯 없음
            return {}
        hit = self.cache.get(mid)
        if hit and hit[0] > time.time():
            return hit[1]
        out = {**self.search_slots(mid), **self.mart_slots(mid)}
        out = {k: v for k, v in out.items() if v}               # 빈 슬롯은 화면에서 숨긴다
        if out:                                                # 빈 결과는 캐시하지 않는다
            self.cache[mid] = (time.time() + self.ttl, out)
        return out


# ------------------------------------------------------------------ 5. 자동완성
def build_autocomplete(con, until=UNTIL):
    """최근 24시간 '검색 → 클릭' 통계를 키워드별로 모으고 초성·자모·한영 키 필드를 붙인다."""
    rows = con.execute(f"""SELECT q, COUNT(*) n FROM segment WHERE lt='clk' AND q IS NOT NULL
        AND ts >= TIMESTAMP '{until}' - INTERVAL 24 HOUR AND ts < TIMESTAMP '{until}'
        GROUP BY q ORDER BY n DESC""").fetchall()
    return [{"keyword": q, "stats": n, "chosung": hangul.chosung(q), "jamo": hangul.jamo(q),
             "english": hangul.eng_keys(q)} for q, n in rows]


def autocomplete(docs, q, k=8):
    """입력 꼴에 따라 조회할 필드를 고른다 — 자음만이면 초성, 영문이면 한영 키, 그 밖에는 자모."""
    q = q.strip()
    if hangul.is_chosung_only(q):
        field, key = "chosung", q
    elif q.isascii():
        field, key = "english", q
    else:
        field, key = "jamo", hangul.jamo(q)
    return [d["keyword"] for d in docs if d[field].startswith(key)][:k]


# ------------------------------------------------------------------ 배치 1회 + API
def run_batch(store, until=UNTIL):
    con = duckdb.connect(DB)
    t = time.time()
    build_all(con, until, verbose=False)
    n_cf = build_cf_marts(con, until)
    keys = {"recommendation_mart": "mid", "pnr_user_based": "mid",
            "related_deal_by_deal": "deal", "related_deal_by_keyword": "keyword"}
    report = {"cf_rows": n_cf}
    for svc, key in keys.items():
        path, n = fetch(con, svc)
        new = store.bulk_index(svc, path, key)
        old = store.swap_alias(svc, new)
        report[svc] = {"docs": n, "index": new, "replaced": old}
    on_sale = {r[0] for r in con.execute("SELECT id FROM deal WHERE id % 50 <> 0").fetchall()}  # 2% 품절
    atc = build_autocomplete(con, until)
    con.close()
    report["sec"] = round(time.time() - t, 1)
    return report, on_sale, atc


STORE = IndexStore()
STATE = {}

try:
    from contextlib import asynccontextmanager

    from fastapi import FastAPI

    @asynccontextmanager
    async def lifespan(_):
        _, STATE["on_sale"], STATE["atc"] = run_batch(STORE)
        STATE["front"] = Front(STORE, STATE["on_sale"])
        yield

    app = FastAPI(title="memebox-lab", lifespan=lifespan)

    @app.get("/memebox/recom")
    def recom(mid: int | None = None):
        return STATE["front"].recommend(mid)

    @app.get("/memebox/atc")
    def atc(q: str):
        return {"q": q, "keywords": autocomplete(STATE["atc"], q)}
except ImportError:
    app = None


if __name__ == "__main__":
    report, on_sale, atc = run_batch(STORE)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    front = Front(STORE, on_sale)
    con = duckdb.connect(DB, read_only=True)
    name = dict(con.execute("SELECT id, name FROM deal").fetchall())
    mid = con.execute("""SELECT mid FROM RecommendationMart GROUP BY mid HAVING COUNT(*) >= 4
                         ORDER BY mid LIMIT 1""").fetchone()[0]
    for slot, deals in front.recommend(mid).items():
        show = [name[d["deal"]] + f"({d['type']})" if isinstance(d, dict) else name[d] for d in deals[:4]]
        print(f"[{Front.TITLES[slot]}] {len(deals)}개  {show}")
    print("비회원:", front.recommend(None))
    for q in ("ㅌㅌ", "틴ㅌ", "xlsx", "tnqns", "ㄴㅈㅇ"):
        print(f"자동완성 {q!r:8} → {autocomplete(atc, q)}")
