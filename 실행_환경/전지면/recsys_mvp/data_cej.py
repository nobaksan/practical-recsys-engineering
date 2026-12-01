"""실전_데이터_레이크하우스 CEJ(Customer Experience Journey) 어댑터.

bronze/cej/raw_events: 전자제품 고객 여정 이벤트 — LG전자·삼성전자 제품을
유튜브리뷰/인스타광고/다나와비교/네이버검색/구글/직접유입 채널을 오가며 탐색·비교·구매.
이 책에서 만든 "전지면" 을 그대로 쓴다: channel=surface, event_type=action, sku=item.

SESSION_START 처럼 SKU 없는 이벤트는 유입 맥락이지만 아이템 토큰이 없어 시퀀스에서 제외한다.
아이템 텍스트 임베딩은 brand+category+model 문자열의 TF-IDF→SVD.
"""
import pandas as pd
import numpy as np

from .data import register_actions

CEV_ACTION = {"PRODUCT_VIEW": "view", "COMPARE_SPECS": "compare", "ADD_TO_CART": "cart",
              "CHECKOUT_START": "checkout", "PURCHASE_SUCCESS": "purchase", "SESSION_START": "session"}


def load_cej(path, min_len=3, max_len=64, emb_dim=13, seed=0, max_users=None):
    register_actions(CEV_ACTION.values())
    df = pd.read_csv(path)
    df = df.sort_values(["user_id", "event_time"])

    sku_ids = {s: i for i, s in enumerate(sorted(df.sku.dropna().unique()))}
    brand_ids = {b: i for i, b in enumerate(df.brand.dropna().unique())}
    meta = df.dropna(subset=["sku"]).drop_duplicates("sku").set_index("sku")

    items = []
    for sku, iid in sku_ids.items():
        m = meta.loc[sku]
        items.append({"id": iid, "sku": sku, "topic": -1,
                      "author": brand_ids.get(m["brand"], -1), "type": m["category"],
                      "text": f'{m["brand"]} {m["category"]} {m["model"]} {sku}',
                      "pop": 1.0, "price": float(m["price"] or 0)})

    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    emb_dim = min(emb_dim, len(items) - 1)
    corpus = [it["text"] for it in items]
    X = TfidfVectorizer().fit_transform(corpus)
    emb = TruncatedSVD(emb_dim, random_state=seed).fit_transform(X)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    for i, it in enumerate(items):
        it["text_emb"] = emb[i].astype(np.float32)
        it.pop("text")

    users = []
    uidx = 0
    for uid, g in df.groupby("user_id"):
        evs = []
        for _, r in g.iterrows():
            if pd.isna(r["sku"]) or r["sku"] not in sku_ids:
                continue
            evs.append({"item": sku_ids[r["sku"]], "action": CEV_ACTION.get(r["event_type"], "view"),
                        "surface": r["channel"], "ts": int(pd.Timestamp(r["event_time"]).timestamp()),
                        "dwell": int(r["dwell_seconds"] or 0)})
        if len(evs) < min_len:
            continue
        evs = evs[-max_len:]
        liked = [e["item"] for e in evs if e["action"] in ("cart", "checkout", "purchase")]
        prof = emb[liked].mean(0) if liked else emb[[e["item"] for e in evs]].mean(0)
        users.append({"uid": uidx, "raw_uid": uid, "events": evs, "profile": prof.astype(np.float32)})
        uidx += 1
    if max_users and len(users) > max_users:
        rng = np.random.default_rng(seed)
        users = [users[i] for i in rng.choice(len(users), max_users, replace=False)]
    for it in items:
        it["pop"] = float(np.log1p(sum(1 for u in users for e in u["events"] if e["item"] == it["id"])))
    print(f"  cej users={len(users)} items={len(items)} actions={len(set(e['action'] for u in users for e in u['events']))}")
    return users, items, None
