"""AlphaRec-lite: 고정 텍스트 임베딩 + 학습 MLP. 구간별 유저 벡터 + 관심사 프로필 late fusion → ANN.

축소 노트: 원본의 LightGCN 인터랙션 반영은 생략, 웜/콜드 아이템 공통 경로(텍스트→MLP)만 둔다.
신규 아이템은 학습한 적 없어도 text_emb → MLP 로 같은 공간에 표현돼 즉시 추천 가능.
블루-그린: 새 벡터 테이블을 만든 뒤 포인터를 바꿔 서빙 중 혼합을 막는다.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AlphaRec(nn.Module):
    def __init__(self, n_items, text_dim=32, d=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(text_dim, d), nn.ReLU(), nn.Linear(d, d))
        self.prof_proj = nn.Linear(text_dim, d)
        self.n_items = n_items
        self.temp = nn.Parameter(torch.tensor(10.0))

    def item_vecs(self, text_emb):  # (I, text_dim) → (I, d)
        return self.mlp(text_emb)

    def user_vecs(self, histories, item_vecs, profiles, windows=(4, 16, 10**9)):
        """구간(단/중/장)별 소비 아이템 벡터 평균 + 프로필 projection (late fusion). → (B, 3, d)"""
        out = []
        for w in windows:
            v = []
            for evs in histories:
                ids = [e["item"] for e in evs[-w:]] or [0]
                v.append(item_vecs[ids].mean(0))
            v = torch.stack(v) + self.prof_proj(profiles)
            out.append(v)
        return torch.stack(out, 1)

    def train_scores(self, histories, item_vecs, profiles):
        """첫 구간(단기) 벡터로 전체 아이템 점수 → next-item CE 학습용."""
        u = self.user_vecs(histories, item_vecs, profiles)[:, 0]
        return F.normalize(u, dim=-1) @ F.normalize(item_vecs, dim=-1).T * self.temp


class AnnIndex:
    """블루-그린 색인. build() 로 새 테이블을 만든 뒤 swap — 서빙 중 섞임 없음."""

    def __init__(self):
        self._vecs = None

    def build(self, vecs: torch.Tensor):
        self._vecs = F.normalize(vecs.detach(), dim=-1)

    def search(self, queries: torch.Tensor, k=20):
        q = F.normalize(queries, dim=-1)
        return (q @ self._vecs.T).topk(min(k, self._vecs.shape[0]), dim=-1)

    def retrieve_merged(self, histories, model: AlphaRec, item_vecs, profiles, k=20):
        """구간별 ANN 결과를 라운드 로빈으로 합쳐 K개 — 원본과 같은 병합 방식."""
        u = model.user_vecs(histories, item_vecs, profiles)  # (B,3,d)
        picked = []
        for b in range(u.shape[0]):
            seen, cand = set(), []
            pools = [self.search(u[b, g].unsqueeze(0), k).indices[0].tolist() for g in range(u.shape[1])]
            i = 0
            while len(cand) < k and any(pools):
                p = pools[i % len(pools)]
                if p:
                    c = p.pop(0)
                    if c not in seen:
                        seen.add(c)
                        cand.append(c)
                i += 1
            picked.append(cand)
        return picked
