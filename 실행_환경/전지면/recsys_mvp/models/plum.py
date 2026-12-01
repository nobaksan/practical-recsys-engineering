"""PLUM-lite: 유저 이력 → 밀집 프로필 → 취향 커뮤니티 → 커뮤니티 선호 아이템 검색.

원본 PLUM 은 LLM 이 유저 이력을 자연어 프로필로 요약하고 비슷한 취향의
커뮤니티를 찾아 그 집단이 좋아한 아이템을 가져온다 — 여기선 이력 아이템의
밀집 임베딩(BGE-M3 우선, 없으면 text_emb)을 액션 가중합해 유저 벡터를
만들고, 그 위에 k-means 커뮤니티를 만든다.
"""
import numpy as np
import torch
import torch.nn.functional as F

ACTION_W = {"skip": .3, "view": 1., "click": 1., "watch_full": 2., "compare": 1.5,
            "chat": 1.5, "wishlist": 2., "cart": 2., "checkout": 2.5,
            "purchase": 3., "buy": 3., "service": 1.}


def vecs_of(items):
    key = "bge_emb" if "bge_emb" in items[0] else "text_emb"
    return torch.tensor(np.stack([it[key] for it in items]), dtype=torch.float32)


def user_vecs(hists, vecs):
    """(U, d) — 최근 행동일수록·깊은 퍼널일수록 가중."""
    out = torch.zeros(len(hists), vecs.shape[1])
    for i, h in enumerate(hists):
        for t, e in enumerate(h):
            out[i] += vecs[e["item"]] * ACTION_W.get(e["action"], 1.) * (1 + t / max(len(h), 1))
    return F.normalize(out, dim=-1)


class PlumRetriever:
    def __init__(self, n_items, n_comm=48):
        self.n_items, self.n_comm = n_items, n_comm
        self.centroids = self.item_scores = self.vecs = None

    def fit(self, users, items, seed=0):
        self.vecs = vecs_of(items)
        hists = [u["events"][:-1] or u["events"] for u in users]
        v = user_vecs(hists, self.vecs)
        torch.manual_seed(seed)
        c = F.normalize(v[torch.randperm(len(v))[:self.n_comm]].clone(), dim=-1)
        asg = torch.zeros(len(v), dtype=torch.long)
        for _ in range(20):  # k-means (코사인)
            asg = (v @ c.T).argmax(1)
            for k in range(self.n_comm):
                m = asg == k
                if m.any():
                    c[k] = F.normalize(v[m].mean(0, keepdim=True), dim=-1)[0]
        self.centroids = c
        sc = torch.zeros(self.n_comm, self.n_items)
        for i, h in enumerate(hists):
            for e in h:
                sc[asg[i], e["item"]] += ACTION_W.get(e["action"], 1.)
        self.item_scores = sc
        return self

    def retrieve(self, hists, k=30):
        """커뮤니티 소프트 배정 → 커뮤니티 선호 가중합 → top-k."""
        v = user_vecs(hists, self.vecs)
        w = (v @ self.centroids.T / 0.1).softmax(-1)
        return (w @ self.item_scores).topk(min(k, self.n_items), -1).indices.tolist()

    def state(self):
        return {"c": self.centroids, "s": self.item_scores}

    def load_state(self, d, items):
        self.centroids, self.item_scores = d["c"], d["s"]
        self.n_items = self.item_scores.shape[1]
        self.vecs = vecs_of(items)
