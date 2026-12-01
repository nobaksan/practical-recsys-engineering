"""10장 — Mahout Taste 와 같은 정의의 협업 필터링.

Apache Mahout 0.13.0(미미박스가 쓴 버전)의 org.apache.mahout.cf.taste.impl 을 읽고 수식을 그대로 옮겼다.
Java 객체 대신 희소 행렬 곱으로 한꺼번에 계산할 뿐, 값은 같다.

- 유사도는 두 유저가 **함께 가진 아이템만** 놓고 계산한다 (AbstractSimilarity).
  겹치는 아이템이 없거나 분모가 0이면 NaN — 이웃에서 빠진다.
- 이웃: ThresholdUserNeighborhood — 유사도 >= 임계값 인 모든 유저.
- 추정: 이웃(또는 유사 아이템) 선호의 유사도 가중 평균. 근거가 1개 이하면 NaN.
- 후보: 유저 기반은 이웃이 가진 아이템, 아이템 기반은 '내 아이템을 가진 유저들이 가진 아이템'.
"""
import numpy as np
import scipy.sparse as sp

EPS = 1e-12


class DataModel:
    """GenericDataModel: (user, item, preference) 삼중항 → CSR 행렬."""

    def __init__(self, triples):
        users = sorted({u for u, _, _ in triples})
        items = sorted({i for _, i, _ in triples})
        self.uidx = {u: k for k, u in enumerate(users)}
        self.iidx = {i: k for k, i in enumerate(items)}
        self.users, self.items = np.array(users), np.array(items)
        r = np.array([self.uidx[u] for u, _, _ in triples])
        c = np.array([self.iidx[i] for _, i, _ in triples])
        v = np.array([p for _, _, p in triples], dtype=np.float64)
        self.R = sp.csr_matrix((v, (r, c)), shape=(len(users), len(items)))
        self.R.sum_duplicates()
        self.B = (self.R > 0).astype(np.float64).tocsr()


# ------------------------------------------------------------------ 유사도 (블록 단위)
def _co_rated_sums(X, BX, Y, BY):
    """X 의 각 행 × Y 의 각 행에 대해, 함께 가진 열만 놓고 합을 구한다."""
    d = lambda m: m.toarray() if sp.issparse(m) else m
    n = d(BX @ BY.T)
    sxy = d(X @ Y.T)
    sx, sy = d(X @ BY.T), d(BX @ Y.T)
    sx2, sy2 = d(X.multiply(X) @ BY.T), d(BX @ Y.multiply(Y).T)
    return n, sxy, sx, sy, sx2, sy2


def pearson(X, BX, Y, BY):
    """PearsonCorrelationSimilarity — 함께 가진 항목에서 평균을 빼고 코사인."""
    n, sxy, sx, sy, sx2, sy2 = _co_rated_sums(X, BX, Y, BY)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx, my = sx / n, sy / n
        cxy, cx2, cy2 = sxy - my * sx, sx2 - mx * sx, sy2 - my * sy
        den = np.sqrt(cx2) * np.sqrt(cy2)
        s = cxy / den
    s[(n == 0) | (den < EPS)] = np.nan
    return np.clip(s, -1.0, 1.0)


def uncentered_cosine(X, BX, Y, BY):
    """UncenteredCosineSimilarity — 평균을 빼지 않은 코사인. 역시 함께 가진 항목만."""
    n, sxy, _, _, sx2, sy2 = _co_rated_sums(X, BX, Y, BY)
    with np.errstate(divide="ignore", invalid="ignore"):
        den = np.sqrt(sx2) * np.sqrt(sy2)
        s = sxy / den
    s[(n == 0) | (den < EPS)] = np.nan
    return np.clip(s, -1.0, 1.0)


def tanimoto(X, BX, Y, BY):
    """TanimotoCoefficientSimilarity — 값은 무시하고 집합만 본다. |A∩B| / |A∪B|."""
    inter = (BX @ BY.T).toarray()
    a = np.asarray(BX.sum(1)).ravel()[:, None]
    b = np.asarray(BY.sum(1)).ravel()[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = inter / (a + b - inter)
    s[inter == 0] = np.nan
    return s


def _xlogx(x):
    return np.where(x > 0, x * np.log(np.where(x > 0, x, 1)), 0.0)


def loglikelihood(X, BX, Y, BY, n_total):
    """LogLikelihoodSimilarity — 2x2 분할표의 우도비 G². 값은 무시. 1 - 1/(1+LLR)."""
    k11 = (BX @ BY.T).toarray()
    a = np.asarray(BX.sum(1)).ravel()[:, None]
    b = np.asarray(BY.sum(1)).ravel()[None, :]
    k12, k21 = b - k11, a - k11
    k22 = n_total - a - b + k11
    ent = lambda *ks: _xlogx(sum(ks)) - sum(_xlogx(k) for k in ks)
    row, col, mat = ent(k11 + k12, k21 + k22), ent(k11 + k21, k12 + k22), ent(k11, k12, k21, k22)
    llr = np.maximum(0.0, 2.0 * (row + col - mat))
    s = 1.0 - 1.0 / (1.0 + llr)
    s[k11 == 0] = np.nan
    return s


SIMS = {"pearson": pearson, "cosine": uncentered_cosine, "tanimoto": tanimoto, "llr": loglikelihood}


def _sim(name, X, BX, Y, BY, n_total):
    f = SIMS[name]
    return f(X, BX, Y, BY, n_total) if name == "llr" else f(X, BX, Y, BY)


# ------------------------------------------------------------------ 추천기
def user_based(dm, sim="pearson", threshold=0.8, how_many=10, users=None, block=1024):
    """GenericUserBasedRecommender + ThresholdUserNeighborhood.
    반환: {user: [(item, estimate), ...]}, 통계."""
    R, B = dm.R, dm.B
    rows = range(R.shape[0]) if users is None else [dm.uidx[u] for u in users if u in dm.uidx]
    rows = list(rows)
    out, stats = {}, {"no_neighbor": 0, "no_estimate": 0, "tie_at_k": 0, "n": 0}
    for s in range(0, len(rows), block):
        idx = rows[s:s + block]
        S = _sim(sim, R[idx], B[idx], R, B, R.shape[1])
        S[np.arange(len(idx)), idx] = np.nan                    # 자기 자신 제외
        nb = np.nan_to_num(S, nan=-np.inf) >= threshold
        W = np.where(nb, S, 0.0)
        num = sp.csr_matrix(W) @ R                              # Σ sim·pref
        den = sp.csr_matrix(W) @ B                              # Σ sim  (그 아이템을 가진 이웃만)
        cnt = sp.csr_matrix(nb.astype(np.float64)) @ B          # 근거 수
        num, den, cnt = num.toarray(), den.toarray(), cnt.toarray()
        for k, r in enumerate(idx):
            stats["n"] += 1
            if not nb[k].any():
                stats["no_neighbor"] += 1
                continue
            est = np.full(R.shape[1], -np.inf)
            ok = (cnt[k] >= 2) & (B[r].toarray().ravel() == 0)
            est[ok] = num[k, ok] / den[k, ok]
            out[dm.users[r]], tie = _top(est, dm.items, how_many)
            stats["no_estimate"] += not out[dm.users[r]]
            stats["tie_at_k"] += tie
    return out, stats


def item_similarity(dm, sim="cosine"):
    Rt, Bt = dm.R.T.tocsr(), dm.B.T.tocsr()
    S = _sim(sim, Rt, Bt, Rt, Bt, dm.R.shape[0])
    np.fill_diagonal(S, np.nan)
    return S


def item_based(dm, sim="cosine", how_many=10, users=None, boolean=False, S=None):
    """GenericItemBasedRecommender. boolean=True 면 GenericBooleanPrefItemBasedRecommender
    (가중 평균 대신 유사도 합)."""
    S = item_similarity(dm, sim) if S is None else S
    mask = ~np.isnan(S)
    S0 = np.nan_to_num(S)
    co = (dm.B.T @ dm.B).toarray() > 0                         # 같은 유저가 가진 적 있는 아이템 쌍
    rows = range(dm.R.shape[0]) if users is None else [dm.uidx[u] for u in users if u in dm.uidx]
    out, stats = {}, {"no_estimate": 0, "tie_at_k": 0, "n": 0}
    for r in rows:
        stats["n"] += 1
        p = dm.R[r].indices
        pv = dm.R[r].data
        cand = co[p].any(0)
        cand[p] = False
        if boolean:
            est = np.where(mask[:, p].any(1), S0[:, p].sum(1), -np.inf)
        else:
            cnt = mask[:, p].sum(1)
            den = S0[:, p].sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                est = np.where(cnt >= 2, (S0[:, p] @ pv) / den, -np.inf)
        est = np.where(cand, est, -np.inf)
        out[dm.users[r]], tie = _top(est, dm.items, how_many)
        stats["no_estimate"] += not out[dm.users[r]]
        stats["tie_at_k"] += tie
    return out, stats


def _top(est, items, k):
    """점수 내림차순, 동점은 아이템 id 오름차순(Mahout 은 동점 순서를 보장하지 않는다).
    tie=True 면 k 번째와 k+1 번째 점수가 같다 — 잘린 자리가 사실상 임의라는 뜻."""
    valid = np.isfinite(est)
    if not valid.any():
        return [], False
    order = np.lexsort((items, -np.where(valid, est, -1e300)))
    order = [o for o in order if valid[o]]
    top = order[:k]
    tie = len(order) > k and np.isclose(est[order[k - 1]], est[order[k]])
    return [(items[o].item(), float(est[o])) for o in top], bool(tie)
