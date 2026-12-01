"""15장 — 전지면 서빙 데모: 실시간 이벤트 3건을 넣고 추천을 받는다.

실행:  ARTIFACTS=artifacts_lge.pt NBRS=artifacts_lge_nbrs.json ../.venv/bin/python serve_demo.py
"""
import json
import time

from fastapi.testclient import TestClient

from recsys_mvp.serving import B, app

with TestClient(app) as c:
    items = B["items"]
    by_sku = {it["sku"]: it["id"] for it in items}
    tv = next(it for it in items if it["type"] == "tvs")
    soundbar = next(it for it in items if it["type"] == "home-audio")
    uid = 900001
    events = [{"item": tv["id"], "action": "view", "surface": "youtube_review", "ts": 1},
              {"item": tv["id"], "action": "compare", "surface": "danawa_compare", "ts": 2},
              {"item": soundbar["id"], "action": "view", "surface": "naver_search", "ts": 3}]
    for e in events:
        print("POST /ingest", json.dumps({**e, "item": items[e["item"]]["sku"]}, ensure_ascii=False),
              c.post(f"/ingest/{uid}", json=e).json())
    t = time.perf_counter()
    r = c.get("/recommend", params={"user_id": uid, "k": 8}).json()
    ms = (time.perf_counter() - t) * 1000
    print(f"GET /recommend?user_id={uid}&k=8  ({ms:.0f} ms)")
    for x in r["items"]:
        it = items[x["item"]]
        print(f"  {it['sku']:<16} {it['type']:<22} via={'+'.join(x['via']) or '-'}  {it['name'][:30]}")
    lat = []
    for _ in range(20):
        t = time.perf_counter(); c.get("/recommend", params={"user_id": uid, "k": 8}); lat.append((time.perf_counter() - t) * 1000)
    lat.sort()
    print(f"지연(20회) p50={lat[10]:.0f} ms  p95={lat[18]:.0f} ms")
    print("빈 이력:", c.get("/recommend", params={"user_id": 1, "k": 3}).json())
