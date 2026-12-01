# 실행_환경/memebox_lab/evaluate.py
def purchase_clusters(con):
    out = defaultdict(set)
    for mid, g, age in con.execute("SELECT mid, gender, age FROM users").fetchall():
        out[f"{age}-{g}"].add(mid)
    return out

def clusters(con):
    out = defaultdict(set)
    for mid, g, age in con.execute("SELECT mid, gender, age FROM users").fetchall():
        if g == "M":
            out["M00"].add(mid)
        else:
            for k in (age - 1, age, age + 1):
                if 1 <= k <= 11:
                    out[f"F{k:02d}"].add(mid)
    return out
