# 실행_환경/memebox_lab/cf.py
def item_based(dm, sim="cosine", how_many=10, users=None, boolean=False, S=None):
    S = item_similarity(dm, sim) if S is None else S
    mask = ~np.isnan(S)
    S0 = np.nan_to_num(S)
    co = (dm.B.T @ dm.B).toarray() > 0
    rows = range(dm.R.shape[0]) if users is None else [dm.uidx[u] for u in users if u in dm.uidx]
    out, stats = {}, {"no_estimate": 0, "tie_at_k": 0, "n": 0}
    for r in rows:
        stats["n"] += 1
        p, pv = dm.R[r].indices, dm.R[r].data
        cand = co[p].any(0); cand[p] = False
        if boolean:
            est = np.where(mask[:, p].any(1), S0[:, p].sum(1), -np.inf)
        else:
            cnt, den = mask[:, p].sum(1), S0[:, p].sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                est = np.where(cnt >= 2, (S0[:, p] @ pv) / den, -np.inf)
        est = np.where(cand, est, -np.inf)
        out[dm.users[r]], tie = _top(est, dm.items, how_many)
        stats["no_estimate"] += not out[dm.users[r]]
        stats["tie_at_k"] += tie
    return out, stats
