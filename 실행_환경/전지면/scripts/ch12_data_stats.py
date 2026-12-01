"""12장 — run_final.py 와 같은 설정(시드 7)으로 만든 LG 여정 데이터의 통계.

실행:  cd 실행_환경/전지면 && ../.venv/bin/python scripts/ch12_data_stats.py
출력:  표준출력 (책에는 ../검증_근거/12장_데이터_통계.txt 로 저장)
emb_model 은 유저 생성 뒤에만 쓰이므로 생략해도 유저·이벤트는 run_final.py 와 같다.
"""
import json
import sys
from collections import Counter

sys.path.insert(0, ".")
import numpy as np

from recsys_mvp.data import InteractionStore
from recsys_mvp.data_lge import PERSONAS, load_lge, parse_catalog

SITEMAP = "data/lge_sitemap_product-detail-list.xml"
TEXTS = "data/lge_product_texts.json"


def pct(c, n):
    return " ".join(f"{k}={v:,}({v / n:.1%})" for k, v in c.most_common())


raw_lines = sum(1 for line in open(SITEMAP) if "/product/" in line)
cat = parse_catalog(SITEMAP)
names = json.load(open(TEXTS))
print("== 카탈로그 ==")
print(f"  사이트맵 /product/ 줄 {raw_lines:,} → 모델코드 중복 제거 {len(cat):,} SKU")
cats = Counter(c["cat"] for c in cat)
print(f"  카테고리 {len(cats)}종, 시리즈 {len({c['series'] for c in cat}):,}종")
print("  카테고리별 SKU 상위 8: " + ", ".join(f"{k} {v}" for k, v in cats.most_common(8)))
print(f"  실제 상품명 수집 {sum(1 for c in cat if c['sku'] in names):,} / {len(cat):,}")

users, items, _ = load_lge(SITEMAP, n_personas=40000, max_users=40000, seed=7, texts_path=TEXTS)
evs = [e for u in users for e in u["events"]]
n_ev = len(evs)
print("== 유저·이벤트 (seed 7) ==")
print(f"  페르소나 생성 40,000 → 이벤트 3개 이상 유저 {len(users):,} (회원 {sum(u['member'] for u in users):,})")
print(f"  이벤트 {n_ev:,}, 유저당 평균 {n_ev / len(users):.1f}")
print("  페르소나: " + pct(Counter(str(u["persona"]) for u in users), len(users)))
print("  액션: " + pct(Counter(e["action"] for e in evs), n_ev))
print("  지면: " + pct(Counter(e["surface"] for e in evs), n_ev))
for kind in (True, False):
    us = [u for u in users if u["member"] == kind]
    lens = np.array([len(u["events"]) for u in us])
    print(f"  {'회원' if kind else '비회원'} {len(us):,}명: 이력 길이 평균 {lens.mean():.1f}, 중앙값 {np.median(lens):.0f}, "
          f"32(상한) {np.mean(lens == 32):.1%}")
lens = np.array([len(u["events"]) for u in users])
print("  이력 길이 분포: " + " ".join(f"{a}~{b}={np.mean((lens >= a) & (lens <= b)):.1%}"
                                    for a, b in ((3, 4), (5, 8), (9, 16), (17, 31), (32, 32))))
svc = sum(1 for u in users if any(e["action"] == "service" for e in u["events"]))
print(f"  service 이벤트가 있는 유저 {svc:,}")

cut = int(len(users) * 0.8)
train_u, eval_u = users[:cut], users[cut:]
store = InteractionStore(eval_u)
print("== 유저 분할 (train_ratio 0.8) ==")
print(f"  학습 {len(train_u):,} / 평가 {len(eval_u):,} (평가 회원 {sum(u['member'] for u in eval_u):,})")
cold = sum(1 for u in eval_u if len(store.batch[u["uid"]]) <= 3)
print(f"  평가 유저 중 정답 직전 이력 3개 이하(콜드) {cold:,}")
ho = [u["events"][-1] for u in eval_u]
print("  정답(마지막 이벤트) 액션: " + pct(Counter(e["action"] for e in ho), len(ho)))
print("  정답 지면: " + pct(Counter(e["surface"] for e in ho), len(ho)))
ai = [e for e in ho if e["surface"] == "ai_chat"]
print("  ai_chat 정답의 액션: " + pct(Counter(e["action"] for e in ai), len(ai)))
pu = sum(1 for u in eval_u
         if (idx := [j for j, e in enumerate(u["events"]) if e["action"] == "purchase"]) and idx[-1] >= 2)
print(f"  구매 타깃 평가 대상(구매 이벤트 앞에 이력 2개 이상) {pu:,}")

print("== InteractionStore: 배치 + 실시간, (아이템, 액션) 중복 제거 ==")
u = next(x for x in eval_u if x["member"] and any(e["action"] == "service" for e in x["events"])
         and len(x["events"]) <= 12)
name = {it["id"]: it["name"] for it in items}
print(f"  uid={u['uid']} persona={u['persona']} member={u['member']} 이벤트 {len(u['events'])}개")
for e in u["events"]:
    print(f"    {e['ts']} {e['surface']:<16s} {e['action']:<9s} {items[e['item']]['sku']:<16s} {name[e['item']][:28]}")
print(f"  batch {len(store.batch[u['uid']])}개 + live {len(store.live[u['uid']])}개")
dup = dict(u["events"][-2])
dup["ts"] += 1
store.append_live(u["uid"], dup)
h = store.history(u["uid"])
print(f"  같은 (아이템, 액션)을 live 에 한 번 더 넣은 뒤 history() {len(h)}개 — 마지막: "
      f"{h[-1]['action']} {items[h[-1]['item']]['sku']} ts={h[-1]['ts']}")
