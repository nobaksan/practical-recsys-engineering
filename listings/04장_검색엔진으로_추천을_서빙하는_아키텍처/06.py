# 실행_환경/memebox_lab/serving.py
def autocomplete(docs, q, k=8):
    q = q.strip()
    if hangul.is_chosung_only(q):
        field, key = "chosung", q
    elif q.isascii():
        field, key = "english", q
    else:
        field, key = "jamo", hangul.jamo(q)
    return [d["keyword"] for d in docs if d[field].startswith(key)][:k]
