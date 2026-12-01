# 전지면/recsys_mvp/data_lge.py
        past = evs[:-1]
        liked = [e["item"] for e in past if e["action"] in ("cart", "checkout", "purchase", "wishlist")]
        prof = emb[liked].mean(0) if liked else emb[[e["item"] for e in past]].mean(0)
