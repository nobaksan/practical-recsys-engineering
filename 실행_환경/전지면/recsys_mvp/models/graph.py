"""HexaGraph-lite: 공동소비·동일작성자 이웃을 오프라인 선계산 → 타입 쿼터 → 역색인 조회.

원본과 달리 RGCN/GCL 학습은 생략하고 서빙 형태만 맞춘다:
"이웃 관계는 사용자마다 달라지지 않으므로 요청마다 추론하지 않고 주기적으로 미리 계산."
"""
from collections import defaultdict


def build_neighbors(users, items, top_m=30, type_quota=0.4):
    """공동소비 횟수 + 동일 작성자 가산으로 아이템 이웃을 계산. 타입별 쿼터로 쏠림 방지."""
    item_by_id = {it["id"]: it for it in items}
    co = defaultdict(lambda: defaultdict(float))
    for u in users:
        seen = [e["item"] for e in u["events"]]
        for i in range(len(seen)):
            for j in range(i + 1, min(i + 8, len(seen))):
                a, b = seen[i], seen[j]
                co[a][b] += 1.0
                co[b][a] += 1.0
    nbrs = {}
    cap = int(top_m * type_quota)
    for iid, scores in co.items():
        for nb in list(scores):
            if item_by_id[nb]["author"] == item_by_id[iid]["author"]:
                scores[nb] += 0.5  # 작성자 관계 가산 (엣지 타입 구분 상응)
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        per_type = defaultdict(int)
        picked = []
        for nb, s in ranked:
            t = item_by_id[nb]["type"]
            if per_type[t] >= cap:
                continue
            per_type[t] += 1
            picked.append((nb, s, t))
            if len(picked) >= top_m:
                break
        nbrs[iid] = picked
    return nbrs


def retrieve(nbrs, history, k=20, seed_n=8):
    """최근 소비 아이템을 시드로 미리 계산된 이웃을 한 번에 조회 (DOT 역색인 상응)."""
    seeds = [e["item"] for e in history[-seed_n:]]
    score = defaultdict(float)
    for si, sid in enumerate(seeds):
        w = 0.5 + si / max(1, len(seeds))  # 최신 시드 가중
        for nb, s, _t in nbrs.get(sid, []):
            score[nb] += w * s
    return sorted(score.items(), key=lambda x: -x[1])[:k]
