"""13장 — 그래프 이웃 목록에 아이템 자신이 들어 있는지 센다 (같은 상품의 퍼널 이벤트가 연달아 나오면 자기 공동소비가 쌓인다).

실행:  cd 실행_환경/전지면 && python3 scripts/ch13_graph_selfloop.py
"""
import json

nbrs = json.load(open("artifacts_lge_nbrs.json"))
self_in = sum(1 for k, v in nbrs.items() if any(x[0] == int(k) for x in v))
self_top = sum(1 for k, v in nbrs.items() if v and v[0][0] == int(k))
print(f"이웃 목록이 있는 아이템 {len(nbrs):,}")
print(f"자기 자신이 이웃 목록에 든 아이템 {self_in:,}")
print(f"자기 자신이 이웃 1위인 아이템 {self_top:,}")
