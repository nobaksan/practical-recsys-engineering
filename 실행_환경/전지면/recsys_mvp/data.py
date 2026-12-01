"""합성 전지면 로그 시뮬레이터 + InteractionStore (DOT+Dexter 축소).

원본 시나리오: 한 유저가 홈피드/클립/검색/광고/쇼핑을 오가며 액션을 남기고,
지면을 합치면 관심사(육아·여행·야구)가 드러난다.
"""
import numpy as np

SURFACES = ["feed", "clip", "search", "ad", "shop"]
ACTIONS = ["click", "watch_full", "skip", "buy", "search"]
ITEM_TYPES = ["clip", "post", "news", "blog", "ad", "product"]
SURFACE_TYPE = {"feed": ["news", "post", "blog"], "clip": ["clip"], "search": ["post", "news", "blog"],
                "ad": ["ad"], "shop": ["product", "clip"]}


def make_items(n_items=600, n_topics=24, n_authors=80, emb_dim=32, seed=0):
    rng = np.random.default_rng(seed)
    centroids = rng.normal(0, 1, (n_topics, emb_dim))
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    items = []
    for i in range(n_items):
        t = int(rng.integers(n_topics))
        itype = ITEM_TYPES[int(rng.integers(len(ITEM_TYPES)))]
        items.append({
            "id": i, "topic": t, "author": int(rng.integers(n_authors)), "type": itype,
            "text_emb": centroids[t] + 0.25 * rng.normal(0, 1, emb_dim),
            "pop": float(rng.pareto(1.5) + 0.2),
        })
    return items, centroids


def simulate(n_users=400, n_items=600, n_topics=24, seq_range=(30, 70), seed=0):
    rng = np.random.default_rng(seed)
    items, centroids = make_items(n_items, n_topics, seed=seed + 1)
    by_topic = {}
    for it in items:
        by_topic.setdefault(it["topic"], []).append(it["id"])
    item_by_id = {it["id"]: it for it in items}
    users = []
    for u in range(n_users):
        n_int = int(rng.integers(2, 5))
        interests = rng.choice(n_topics, n_int, replace=False)
        w = rng.dirichlet(np.ones(n_int))
        # "자연어 관심사 프로필" = 관심 토픽 센트로이드 평균 (AlphaRec profile 벡터용)
        profile = (centroids[interests] * w[:, None]).sum(0)
        events = []
        L = int(rng.integers(*seq_range))
        for t in range(L):
            ti = int(rng.choice(n_int, p=w))
            topic = int(interests[ti])
            surface = SURFACES[int(rng.integers(len(SURFACES)))]
            pool = [i for i in by_topic.get(topic, []) if item_by_id[i]["type"] in SURFACE_TYPE[surface]] \
                   or by_topic.get(topic, list(range(n_items)))
            # 노이즈: 가끔 관심 밖 아이템
            if rng.random() < 0.15:
                iid = int(rng.integers(n_items))
            else:
                iid = pool[int(rng.integers(len(pool)))]
            rel = float(np.dot(item_by_id[iid]["text_emb"], centroids[topic]))
            act = "buy" if surface == "shop" else "search" if surface == "search" else \
                  ("watch_full" if rel > 0.5 and rng.random() < 0.7 else
                   "click" if rng.random() < 0.7 else "skip")
            events.append({"item": iid, "action": act, "surface": surface, "ts": t})
        users.append({"uid": u, "events": events, "profile": profile.astype(np.float32)})
    return users, items, centroids


ACTION_IDX = {a: i for i, a in enumerate(ACTIONS)}


def register_actions(names):
    """데이터 소스별 액션 어휘 추가 (모델 생성 전에 호출)."""
    for n in names:
        if n not in ACTION_IDX:
            ACTION_IDX[n] = len(ACTIONS)
            ACTIONS.append(n)


def set_action_vocab(names):
    """체크포인트에 저장된 어휘 순서를 그대로 복원 — 서빙/평가 시 정합성.
    사전을 새로 만들지 않고 제자리에서 고친다. `from .data import ACTION_IDX` 로 가져간
    모듈(models/hstu.py)이 옛 사전을 계속 쥐고 있으면 복원이 적용되지 않기 때문이다."""
    ACTIONS.clear(); ACTIONS.extend(names)
    ACTION_IDX.clear(); ACTION_IDX.update({a: i for i, a in enumerate(ACTIONS)})


class InteractionStore:
    """배치 역색인(DOT 상응) + 실시간 버퍼(Dexter 상응)를 합쳐 최신 이력을 돌려준다."""

    def __init__(self, users):
        self.batch = {}
        self.live = {}
        for u in users:
            self.batch[u["uid"]] = list(u["events"])[:-1]
            self.live[u["uid"]] = list(u["events"])[-1:]

    def history(self, uid: int, limit: int = 64):
        seen, out = set(), []
        merged = sorted(self.batch.get(uid, []) + self.live.get(uid, []), key=lambda e: e["ts"], reverse=True)
        for e in merged:
            key = (e["item"], e["action"])
            if key not in seen:
                seen.add(key)
                out.append(e)
        return list(reversed(out))[-limit:]

    def append_live(self, uid: int, event: dict):
        self.live.setdefault(uid, []).append(event)
