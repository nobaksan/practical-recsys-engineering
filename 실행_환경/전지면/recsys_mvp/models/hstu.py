"""HSTU_DCAMS-lite: interleaved (item,action) 시퀀스 → Transformer → 단/중/장기+관심 슬롯 → SlotMax."""
import torch
import torch.nn as nn

from ..common import interval_slots, slot_max
from ..data import ACTION_IDX


class SeqEncoder(nn.Module):
    """아이템/액션을 번갈아 넣는 인코더. 리트리버·랭커·FM 이 공용 (가중치는 각각 별도 학습)."""

    def __init__(self, n_items, n_actions, d=64, n_head=4, n_layers=2, max_len=128):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=n_items)
        self.act_emb = nn.Embedding(n_actions, d)
        self.pos = nn.Embedding(max_len * 2, d)
        layer = nn.TransformerEncoderLayer(d, n_head, 4 * d, batch_first=True, norm_first=True)
        # fast path 는 bool+causal/padding 마스크 조합에서 NaN 을 내므로 표준 경로로 둔다
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)

    def forward(self, item_ids, act_ids, mask):
        """item_ids/act_ids: (B,T) — 반환: 토큰 전체 hidden, item 위치 hidden, mask."""
        B, T = item_ids.shape
        tok = torch.stack([self.item_emb(item_ids), self.act_emb(act_ids)], 2).reshape(B, 2 * T, -1)
        tok = tok + self.pos.weight[: 2 * T]
        tmask = torch.repeat_interleave(mask, 2, dim=1)
        # causal + padding 을 하나의 가산 마스크로 합친다
        # (bool mask 와 src_key_padding_mask 를 동시에 쓰면 fast-path 에서 NaN 이 나온다)
        neg = float("-inf")
        causal = torch.zeros(2 * T, 2 * T, device=tok.device).masked_fill(
            torch.triu(torch.ones(2 * T, 2 * T, dtype=torch.bool, device=tok.device), 1), neg)
        merged = causal.unsqueeze(0) + torch.where(tmask[:, None, :], 0.0, neg)
        # 패딩 행이 전부 -inf 가 되면 softmax NaN → 다음 층에서 0×NaN 으로 유효 행까지 오염.
        # 모든 쿼리에 자기 자신을 허용해 NaN 을 원천 차단한다 (패딩 출력은 아래서 0 으로 덮는다)
        merged.diagonal(dim1=1, dim2=2).fill_(0.0)
        nh = self.enc.layers[0].self_attn.num_heads
        hidden = self.enc(tok, mask=merged.unsqueeze(1).expand(B, nh, 2 * T, 2 * T).reshape(B * nh, 2 * T, 2 * T))
        # 패딩 쿼리 위치는 참조 가능한 키가 없어 NaN 이 되므로 0 으로 덮는다 (masked × 0 = NaN 오염 방지)
        hidden = hidden.masked_fill(~tmask.unsqueeze(-1), 0.0)
        item_hidden = hidden[:, 0::2]
        return item_hidden


class InterestRouter(nn.Module):
    """관심 라우터: 학습된 쿼리가 시퀀스에서 관심 슬롯 N개를 뽑는다 (D-CAMS 축소)."""

    def __init__(self, d, n_slots=4, n_head=4):
        super().__init__()
        self.q = nn.Parameter(torch.randn(n_slots, d) * 0.1)
        self.attn = nn.MultiheadAttention(d, n_head, batch_first=True)

    def forward(self, item_hidden, mask):
        q = self.q.unsqueeze(0).expand(item_hidden.shape[0], -1, -1)
        out, _ = self.attn(q, item_hidden, item_hidden, key_padding_mask=~mask)
        return out


class HstuRetriever(nn.Module):
    def __init__(self, n_items, d=64, n_interest=4):
        super().__init__()
        from ..data import ACTIONS
        self.enc = SeqEncoder(n_items, len(ACTIONS), d)
        self.router = InterestRouter(d, n_interest)
        self.proj = nn.Linear(d, d)
        self.n_items = n_items
        self.temp = nn.Parameter(torch.tensor(10.0))
        self.text_proj = None
        self.register_buffer("item_text", torch.zeros(0))

    def attach_text(self, text: torch.Tensor):
        """아이템 표현 = 학습 ID 임베딩 + 콘텐츠 잔차 (신규/저빈도 아이템도 표현 가능)."""
        self.item_text = text
        self.text_proj = nn.Linear(text.shape[1], self.proj.in_features)

    def _all_item_vecs(self):
        base = self.enc.item_emb.weight[:-1]
        return base if self.text_proj is None else base + self.text_proj(self.item_text)

    def slots(self, item_ids, act_ids, mask):
        h = self.enc(item_ids, act_ids, mask)
        base = interval_slots(h, mask)
        interest = self.router(h, mask)
        return self.proj(torch.cat([base, interest], 1))  # (B, 3+N, d)

    def scores(self, item_ids, act_ids, mask):
        s = self.slots(item_ids, act_ids, mask)
        allv = self._all_item_vecs().unsqueeze(0).expand(s.shape[0], -1, -1)
        return slot_max(s, allv) * self.temp

    def retrieve(self, item_ids, act_ids, mask, k=20):
        return self.scores(item_ids, act_ids, mask).topk(min(k, self.n_items), dim=-1)


def encode_batch(events_list, max_len=64, device="cpu"):
    """events → (item_ids, act_ids, mask) 텐서, 오른쪽 정렬."""
    B = len(events_list)
    items = torch.full((B, max_len), 0, dtype=torch.long)
    acts = torch.zeros(B, max_len, dtype=torch.long)
    mask = torch.zeros(B, max_len, dtype=torch.bool)
    n_items_pad = None
    for b, evs in enumerate(events_list):
        evs = evs[-max_len:]
        off = max_len - len(evs)
        for t, e in enumerate(evs):
            items[b, off + t] = e["item"]
            acts[b, off + t] = ACTION_IDX.get(e["action"], 0)
            mask[b, off + t] = True
    return items.to(device), acts.to(device), mask.to(device)
