# 전지면/recsys_mvp/models/hstu.py
    def forward(self, item_ids, act_ids, mask):
        B, T = item_ids.shape
        tok = torch.stack([self.item_emb(item_ids), self.act_emb(act_ids)], 2).reshape(B, 2 * T, -1)
        tok = tok + self.pos.weight[: 2 * T]
        tmask = torch.repeat_interleave(mask, 2, dim=1)
        neg = float("-inf")
        causal = torch.zeros(2 * T, 2 * T, device=tok.device).masked_fill(
            torch.triu(torch.ones(2 * T, 2 * T, dtype=torch.bool, device=tok.device), 1), neg)
        merged = causal.unsqueeze(0) + torch.where(tmask[:, None, :], 0.0, neg)
        merged.diagonal(dim1=1, dim2=2).fill_(0.0)
        nh = self.enc.layers[0].self_attn.num_heads
        hidden = self.enc(tok, mask=merged.unsqueeze(1).expand(B, nh, 2 * T, 2 * T).reshape(B * nh, 2 * T, 2 * T))
        hidden = hidden.masked_fill(~tmask.unsqueeze(-1), 0.0)
        return hidden[:, 0::2]
