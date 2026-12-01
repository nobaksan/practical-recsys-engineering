# 전지면/recsys_mvp/models/place_hybrid.py
class PlaceHybridRec(nn.Module):
    def __init__(self, text_emb: torch.Tensor, u_item_adj: torch.Tensor,
                 d: int = 64, n_layers: int = 2, tau: float = 0.12):
        super().__init__()
        self.register_buffer("text_emb", text_emb.float())
        self.register_buffer("u_item_adj", u_item_adj)
        self.n_users, self.n_items, self.n_layers, self.tau = u_item_adj.shape[0], text_emb.shape[0], n_layers, tau
        in_dim = text_emb.shape[1]
        self.item_proj = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Linear(d, d))
        self.res_proj = nn.Identity() if in_dim == d else nn.Linear(in_dim, d, bias=False)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def propagate(self, adj: torch.Tensor):
        e_i0 = F.normalize(self.res_proj(self.text_emb) + self.alpha * self.item_proj(self.text_emb), dim=-1)
        e_u0 = F.normalize(torch.sparse.mm(self.u_item_adj, e_i0), dim=-1)
        ego = torch.cat([e_u0, e_i0], dim=0)
        layers, x = [ego], ego
        for _ in range(self.n_layers):
            x = torch.sparse.mm(adj, x)
            layers.append(x)
        out = torch.stack(layers, dim=0).mean(dim=0)
        return out[: self.n_users], out[self.n_users :]

    def infonce_loss(self, u_vecs, i_vecs, u_idx, pos_idx):
        logits = (F.normalize(u_vecs[u_idx], dim=-1) @ F.normalize(i_vecs[pos_idx], dim=-1).T) / self.tau
        return F.cross_entropy(logits, torch.arange(len(u_idx), device=logits.device))
