"""HSTU_DCAMS-lite 통합 랭커: 유저 이력 1회 인코딩 → 후보별 타깃 어텐션 → 슬롯 → SlotMax.

리트리버와 같은 시퀀스 구조지만 "별도로 처음부터 학습". KD 보조 헤드 포함.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import interval_slots, slot_max
from ..data import ACTIONS
from .hstu import SeqEncoder


class UnifiedRanker(nn.Module):
    def __init__(self, n_items, d=64):
        super().__init__()
        self.enc = SeqEncoder(n_items, len(ACTIONS), d)
        self.cand_emb = nn.Embedding(n_items + 1, d, padding_idx=n_items)
        self.slot_proj = nn.Linear(d, d)
        self.aux = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))  # KD 보조 헤드
        self.feat_proj = nn.Linear(11, 1)  # 리트리버 신호(각 리트리버 순위 신호·개수·인기도)
        self.drop = nn.Dropout(0.1)
        self.temp = nn.Parameter(torch.tensor(10.0))
        self.cand_proj = None
        self.register_buffer("item_text", torch.zeros(0))

    def attach_text(self, text: torch.Tensor):
        self.item_text = text
        self.cand_proj = nn.Linear(text.shape[1], self.cand_emb.weight.shape[1])

    def _cand_vecs(self, cand_ids):
        c = self.cand_emb(cand_ids)
        return c if self.cand_proj is None else c + self.cand_proj(self.item_text[cand_ids])

    def user_state(self, item_ids, act_ids, mask):
        return self.enc(item_ids, act_ids, mask)  # (B,T,d) — 한 번만 인코딩, 모든 후보가 공유

    def score_candidates(self, h, mask, cand_ids, feats=None):
        """h: (B,T,d), cand_ids: (B,C) → (B,C). 후보마다 이력 어느 부분을 볼지 다시 계산.

        feats: (B,C,11) 리트리버·이력 신호 — 각 리트리버 내 순위 신호·포함 개수·아이템 인기도.
        """
        c = self._cand_vecs(cand_ids)  # (B,C,d)
        attn = torch.einsum("btd,bcd->btc", h, c) / (h.shape[-1] ** 0.5)
        attn = attn.masked_fill(~mask.unsqueeze(-1), -1e9).softmax(1)  # (B,T,C)
        pooled = self.drop(torch.einsum("btd,btc->bcd", h, attn))  # 후보별 타깃 어텐션 풀링
        base = interval_slots(h, mask).unsqueeze(1).expand(-1, c.shape[1], -1, -1)  # (B,C,3,d)
        slots = F.normalize(self.slot_proj(torch.cat([base, pooled.unsqueeze(2)], 2)), dim=-1)  # (B,C,4,d)
        sim = torch.einsum("bcsd,bcd->bcs", slots, F.normalize(c, dim=-1))  # 후보별 슬롯-후보 코사인
        sc = sim.amax(dim=2) * self.temp  # SlotMax
        return sc + self.feat_proj(feats).squeeze(-1) if feats is not None else sc

    def aux_scores(self, h, mask, cand_ids):
        """보조 헤드: pseudo-label(FM 순위)를 KL 로 맞추는 별도 점수."""
        c = self._cand_vecs(cand_ids)
        attn = torch.einsum("btd,bcd->btc", h, c) / (h.shape[-1] ** 0.5)
        attn = attn.masked_fill(~mask.unsqueeze(-1), -1e9).softmax(1)
        pooled = torch.einsum("btd,btc->bcd", h, attn)
        return self.aux(pooled * c).squeeze(-1)
