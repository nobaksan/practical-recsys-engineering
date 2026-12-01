"""실데이터 어댑터: HuggingFace McAuley-Lab/Amazon-Reviews-2023.

카테고리 = 지면(도메인). 한 유저가 여러 카테고리를 오가며 남긴 리뷰 시퀀스를
simulate() 과 같은 (users, items) 형태로 변환한다.

원본 필드: rating, title, text, parent_asin, user_id, timestamp, verified_purchase.
아이템 텍스트 임베딩은 실제 LLM 임베딩 대신 TF-IDF→SVD(32d)로 대체한다.
"""
from collections import defaultdict

import numpy as np

CATEGORIES = ["Books", "Digital_Music", "All_Beauty", "Appliances"]


def _action(r):
    if r["verified"]:
        return "buy"
    return "watch_full" if r["r"] >= 4 else "click" if r["r"] >= 3 else "skip"


def load_amazon(cats=CATEGORIES, per_cat=30000, min_len=8, max_len=64, emb_dim=32, seed=0):
    from datasets import load_dataset
    rng = np.random.default_rng(seed)

    rows = []
    for c in cats:
        url = ("https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
               f"/resolve/main/raw/review_categories/{c}.jsonl")
        ds = load_dataset("json", data_files=url, split="train", streaming=True)
        for i, r in enumerate(ds):
            if i >= per_cat:
                break
            rows.append({"u": r["user_id"], "i": r["parent_asin"], "r": float(r["rating"] or 0),
                         "ts": int(r["timestamp"] or 0), "cat": c.lower(),
                         "text": f'{r["title"] or ""} {r["text"] or ""}'[:500],
                         "verified": bool(r["verified_purchase"])})
        print(f"  [{c}] {min(per_cat, i + 1)} reviews")

    # 아이템/유저 인덱싱 — 리뷰 2개 이상 아이템만 유지 (신호 확보)
    cnt = defaultdict(int)
    for r in rows:
        cnt[r["i"]] += 1
    keep = {a for a, n in cnt.items() if n >= 2}
    item_ids = {a: k for k, a in enumerate(sorted(keep))}
    texts = defaultdict(list)
    pops = np.zeros(len(item_ids))
    itype, iauth = {}, {}
    events_by_u = defaultdict(list)
    for r in rows:
        a = r["i"]
        if a not in item_ids:
            continue
        iid = item_ids[a]
        itype[iid] = r["cat"]
        iauth[iid] = -1  # 리뷰에 판매자/저자 없음 — 작성자 보너스는 균등 적용
        pops[iid] += 1
        if len(texts[iid]) < 3:
            texts[iid].append(r["text"])
        events_by_u[r["u"]].append({"item": iid, "action": _action(r), "surface": r["cat"], "ts": r["ts"]})

    # 아이템 텍스트 임베딩: TF-IDF → SVD (실제로는 Qwen3/LLM 임베딩 자리)
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    corpus = [" ".join(texts.get(i, ["item"])) for i in range(len(item_ids))]
    X = TfidfVectorizer(max_features=3000, stop_words="english").fit_transform(corpus)
    emb = TruncatedSVD(emb_dim, random_state=seed).fit_transform(X)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)

    items = [{"id": i, "topic": -1, "author": iauth[i], "type": itype[i],
              "text_emb": emb[i].astype(np.float32), "pop": float(np.log1p(pops[i]))}
             for i in range(len(item_ids))]

    users = []
    for u, evs in events_by_u.items():
        evs.sort(key=lambda e: e["ts"])
        evs = [e for e in evs if e["ts"] > 0]
        if not min_len <= len(evs) <= max_len * 3:
            continue
        evs = evs[-max_len:]
        liked = [e["item"] for e in evs if e["action"] in ("watch_full", "buy")]
        prof = emb[liked].mean(0) if liked else emb[[e["item"] for e in evs]].mean(0)
        users.append({"uid": len(users), "events": evs,
                      "profile": prof.astype(np.float32)})
    print(f"  users={len(users)} items={len(items)}")
    return users, items, None
