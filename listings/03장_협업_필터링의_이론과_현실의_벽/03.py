# 실행_환경/memebox_lab/cf.py
class DataModel:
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
