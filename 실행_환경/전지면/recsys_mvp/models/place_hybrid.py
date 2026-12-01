"""AirSPACE Hybrid 장소 추천 모델: LLM(텍스트) 임베딩 + LightGCN + InfoNCE.

NAVER 플레이스 프로덕트 AirSPACE 발표(4.2절)의 융합 구조를 축소 구현한다:
  1. Feature Extraction Layer: 고정 텍스트 임베딩 x_i -> Linear/MLP -> 초기 POI 임베딩 e_i^(0)
  2. K-layer LightGCN: User-POI 이분 그래프의 대칭 정규화 인접 행렬로 협업 신호 전파
     (학습 차수가 0인 콜드 POI는 e_i^(0) 가 그대로 유지돼 100% 커버리지 확보)
  3. InfoNCE Contrastive Learning: 상호작용 쌍의 코사인 유사도를 대조 학습
  4. Region-filtered Retrieval: sido/sigungu 사전 필터링 후 벡터 검색(5.4절 상응)

비교군으로 순수 그래프(GraphOnlyRec)와 순수 텍스트 검색(TextOnlyRec)을 함께 둔다.
"""
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data_local_travel import ACTION_WEIGHTS


def build_bipartite_norm_adj(train_users, n_items):
    """User-POI 이분 그래프의 대칭 정규화 인접 행렬 A_hat = D^{-1/2} A D^{-1/2} 생성.

    노드 0..U-1: 학습 유저, 노드 U..U+I-1: 장소(POI).
    """
    n_users = len(train_users)
    edge_u, edge_i, edge_w = [], [], []
    for u_idx, u in enumerate(train_users):
        seen = {}
        for ev in u["events"]:
            w = ACTION_WEIGHTS.get(ev.get("action", "click"), 1.0)
            iid = ev["item"]
            seen[iid] = max(seen.get(iid, 0.0), w)
        for iid, w in seen.items():
            edge_u.append(u_idx)
            edge_i.append(iid)
            edge_w.append(w)

    u_t = torch.tensor(edge_u, dtype=torch.long)
    i_t = torch.tensor(edge_i, dtype=torch.long) + n_users
    w_t = torch.tensor(edge_w, dtype=torch.float32)

    rows = torch.cat([u_t, i_t])
    cols = torch.cat([i_t, u_t])
    vals = torch.cat([w_t, w_t])

    total_nodes = n_users + n_items
    deg = torch.zeros(total_nodes, dtype=torch.float32)
    deg.index_add_(0, rows, vals)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    norm_vals = vals * deg_inv_sqrt[rows] * deg_inv_sqrt[cols]

    adj = torch.sparse_coo_tensor(
        torch.stack([rows, cols]), norm_vals, (total_nodes, total_nodes)
    ).coalesce()
    # 유저->아이템 행 정규화 행렬 (인덕티브 초기 유저 벡터 e_u0 = U_norm @ e_i0 계산용)
    u_deg = torch.zeros(n_users, dtype=torch.float32)
    u_deg.index_add_(0, u_t, w_t)
    u_norm_vals = w_t / u_deg[u_t].clamp(min=1e-8)
    u_item_adj = torch.sparse_coo_tensor(
        torch.stack([u_t, torch.tensor(edge_i, dtype=torch.long)]),
        u_norm_vals,
        (n_users, n_items),
    ).coalesce()
    item_deg = deg[n_users:]
    return adj, u_item_adj, item_deg


class PlaceHybridRec(nn.Module):
    """AirSPACE Hybrid: 고정 텍스트 임베딩 -> 잔차 투영 MLP -> LightGCN -> InfoNCE."""

    def __init__(self, text_emb: torch.Tensor, u_item_adj: torch.Tensor,
                 d: int = 64, n_layers: int = 2, tau: float = 0.12):
        super().__init__()
        self.register_buffer("text_emb", text_emb.float())
        self.register_buffer("u_item_adj", u_item_adj)
        self.n_users = u_item_adj.shape[0]
        self.n_items = text_emb.shape[0]
        self.n_layers = n_layers
        self.tau = tau

        in_dim = text_emb.shape[1]
        self.item_proj = nn.Sequential(
            nn.Linear(in_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.res_proj = nn.Identity() if in_dim == d else nn.Linear(in_dim, d, bias=False)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def propagate(self, adj: torch.Tensor):
        """K층 LightGCN 전파 후 층별 평균 (콜드 POI 는 텍스트 투영층이 보존됨)."""
        e_i0 = F.normalize(self.res_proj(self.text_emb) + self.alpha * self.item_proj(self.text_emb), dim=-1)
        e_u0 = F.normalize(torch.sparse.mm(self.u_item_adj, e_i0), dim=-1)
        ego = torch.cat([e_u0, e_i0], dim=0)
        layers = [ego]
        x = ego
        for _ in range(self.n_layers):
            x = torch.sparse.mm(adj, x)
            layers.append(x)
        out = torch.stack(layers, dim=0).mean(dim=0)
        return out[: self.n_users], out[self.n_users :]

    def infonce_loss(self, u_vecs, i_vecs, u_idx, pos_idx):
        """배치 내 InfoNCE 대조 손실 (in-batch negatives + cosine similarity / tau)."""
        u_norm = F.normalize(u_vecs[u_idx], dim=-1)
        p_norm = F.normalize(i_vecs[pos_idx], dim=-1)
        logits = (u_norm @ p_norm.T) / self.tau
        labels = torch.arange(len(u_idx), device=logits.device)
        return F.cross_entropy(logits, labels)

    @torch.no_grad()
    def infer_user_vecs(self, eval_users, item_vecs):
        """평가/신규 유저의 이력 POI 임베딩 가중 평균으로 인덕티브 유저 벡터 생성."""
        vecs = []
        for u in eval_users:
            hist = u["events"][:-1]
            if not hist:
                vecs.append(item_vecs.mean(0))
                continue
            ids = torch.tensor([e["item"] for e in hist], dtype=torch.long)
            ws = torch.tensor(
                [ACTION_WEIGHTS.get(e.get("action", "click"), 1.0) * (0.5 + 0.5 * (idx + 1) / len(hist))
                 for idx, e in enumerate(hist)],
                dtype=torch.float32,
            )
            ws = ws / ws.sum().clamp(min=1e-8)
            vecs.append((item_vecs[ids] * ws.unsqueeze(-1)).sum(0))
        return torch.stack(vecs, dim=0)


class GraphOnlyRec(nn.Module):
    """POISAGE / 순수 ID 그래프 비교군: 텍스트 없이 학습 ID 임베딩 + LightGCN."""

    def __init__(self, n_train_users: int, n_items: int, d: int = 64, n_layers: int = 2, tau: float = 0.12):
        super().__init__()
        self.n_users = n_train_users
        self.n_items = n_items
        self.n_layers = n_layers
        self.tau = tau
        self.user_emb = nn.Embedding(n_train_users, d)
        self.item_emb = nn.Embedding(n_items, d)
        nn.init.normal_(self.user_emb.weight, std=0.05)
        nn.init.normal_(self.item_emb.weight, std=0.05)

    def propagate(self, adj: torch.Tensor):
        ego = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        layers = [ego]
        x = ego
        for _ in range(self.n_layers):
            x = torch.sparse.mm(adj, x)
            layers.append(x)
        out = torch.stack(layers, dim=0).mean(dim=0)
        return out[: self.n_users], out[self.n_users :]

    def infonce_loss(self, u_vecs, i_vecs, u_idx, pos_idx):
        u_norm = F.normalize(u_vecs[u_idx], dim=-1)
        p_norm = F.normalize(i_vecs[pos_idx], dim=-1)
        logits = (u_norm @ p_norm.T) / self.tau
        labels = torch.arange(len(u_idx), device=logits.device)
        return F.cross_entropy(logits, labels)

    @torch.no_grad()
    def infer_user_vecs(self, eval_users, item_vecs, item_deg):
        """학습 그래프에 등장한 웜 아이템만 유효(차수 0인 콜드 아이템은 0벡터 처리)."""
        valid_mask = (item_deg > 0).float().unsqueeze(-1)
        masked_items = item_vecs * valid_mask
        vecs = []
        for u in eval_users:
            hist = u["events"][:-1]
            ids = torch.tensor([e["item"] for e in hist], dtype=torch.long)
            v = masked_items[ids].mean(0)
            vecs.append(v)
        return torch.stack(vecs, dim=0), masked_items


def retrieve_top_k(user_vec: torch.Tensor, item_vecs: torch.Tensor, k: int = 20,
                   exclude_ids=None, allowed_ids=None, valid_mask=None):
    """지역(allowed_ids) 사전 필터 및 이력 중복 제외 후 코사인 유사도 top-K 반환."""
    u = F.normalize(user_vec.unsqueeze(0), dim=-1)
    iv = F.normalize(item_vecs, dim=-1)
    scores = (u @ iv.T).squeeze(0)

    if valid_mask is not None:
        scores = scores.masked_fill(~valid_mask, -1e9)
    if allowed_ids is not None:
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask[allowed_ids] = True
        scores = scores.masked_fill(~mask, -1e9)
    if exclude_ids:
        ex = torch.tensor(list(exclude_ids), dtype=torch.long)
        scores[ex] = -1e9

    k_eff = min(k, scores.shape[0])
    vals, idx = torch.topk(scores, k_eff)
    return [int(i) for i, v in zip(idx.tolist(), vals.tolist()) if v > -1e8]


def compute_user_interaction_features(places, train_users):
    """AirSPACE 4.2절의 유저 상호작용 피처(feedback_score, context_score) 집계."""
    raw_score = np.zeros(len(places), dtype=np.float32)
    cat_hits = defaultdict(int)
    for u in train_users:
        for ev in u["events"]:
            pid = ev["item"]
            raw_score[pid] += ACTION_WEIGHTS.get(ev.get("action", "click"), 1.0)
            cat_hits[places[pid]["category"]] += 1
    max_s = float(raw_score.max()) if raw_score.max() > 0 else 1.0
    feedback_score = raw_score / max_s
    max_c = max(cat_hits.values()) if cat_hits else 1
    context_score = {k: v / max_c for k, v in cat_hits.items()}
    return feedback_score, context_score
