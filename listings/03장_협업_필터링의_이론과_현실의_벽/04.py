# 실행_환경/memebox_lab/cf.py
def _co_rated_sums(X, BX, Y, BY):
    d = lambda m: m.toarray() if sp.issparse(m) else m
    n = d(BX @ BY.T)
    sxy = d(X @ Y.T)
    sx, sy = d(X @ BY.T), d(BX @ Y.T)
    sx2, sy2 = d(X.multiply(X) @ BY.T), d(BX @ Y.multiply(Y).T)
    return n, sxy, sx, sy, sx2, sy2

def pearson(X, BX, Y, BY):
    n, sxy, sx, sy, sx2, sy2 = _co_rated_sums(X, BX, Y, BY)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx, my = sx / n, sy / n
        cxy, cx2, cy2 = sxy - my * sx, sx2 - mx * sx, sy2 - my * sy
        den = np.sqrt(cx2) * np.sqrt(cy2)
        s = cxy / den
    s[(n == 0) | (den < EPS)] = np.nan
    return np.clip(s, -1.0, 1.0)

def loglikelihood(X, BX, Y, BY, n_total):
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
