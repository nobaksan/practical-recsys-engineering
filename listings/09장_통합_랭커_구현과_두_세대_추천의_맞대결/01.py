# 전지면/recsys_mvp/models/ranker.py
    def score_candidates(self, h, mask, cand_ids, feats=None):
        c = self._cand_vecs(cand_ids)  # (B, C, d) ID 임베딩 + 텍스트 잔차
        attn = torch.einsum("btd,bcd->btc", h, c) / (h.shape[-1] ** 0.5)
        attn = attn.masked_fill(~mask.unsqueeze(-1), -1e9).softmax(1)
        pooled = self.drop(torch.einsum("btd,btc->bcd", h, attn))
        base = interval_slots(h, mask).unsqueeze(1).expand(-1, c.shape[1], -1, -1)
        slots = F.normalize(self.slot_proj(torch.cat([base, pooled.unsqueeze(2)], 2)), dim=-1)
        sim = torch.einsum("bcsd,bcd->bcs", slots, F.normalize(c, dim=-1))
        sc = sim.amax(dim=2) * self.temp
        return sc + self.feat_proj(feats).squeeze(-1) if feats is not None else sc
