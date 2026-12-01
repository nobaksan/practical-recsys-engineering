"""전체 학습 파이프라인: 시뮬 → 리트리버 학습 → 색인 구축 → 통합 랭커 학습 → (옵션) KD → 저장."""
import json

import numpy as np
import torch
import torch.nn.functional as F

from .data import ACTIONS, InteractionStore, simulate
from .models.alpharec import AlphaRec, AnnIndex
from .models.graph import build_neighbors
from .models.hstu import HstuRetriever, encode_batch
from .models.ranker import UnifiedRanker
from .models.plum import PlumRetriever
from .kd import distill_ranker, train_fm


def _seq_batch(users, max_len):
    evs = [u["events"][:-1] for u in users]
    return encode_batch(evs, max_len), [u["events"][-1]["item"] for u in users]


def train_seq_model(model, users, epochs=3, lr=3e-3, bs=64, label=""):
    opt = torch.optim.Adam(model.parameters(), lr)
    for ep in range(epochs):
        perm = torch.randperm(len(users))
        tot = 0.0
        for i in range(0, len(users), bs):
            batch = [users[j] for j in perm[i:i + bs].tolist()]
            (it, ac, mk), targets = _seq_batch(batch, SEQ_LEN)
            logits = model.scores(it, ac, mk)
            loss = F.cross_entropy(logits, torch.tensor(targets))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"  [{label}] epoch {ep} loss {tot:.2f}")
    return model


def train_alpharec(model, users, items, epochs=3, lr=3e-3, bs=64):
    text = torch.tensor(np.stack([it["text_emb"] for it in items]), dtype=torch.float32)
    prof = torch.tensor(np.stack([u["profile"] for u in users]), dtype=torch.float32)
    hists = [u["events"][:-1] for u in users]
    targets = torch.tensor([u["events"][-1]["item"] for u in users])
    opt = torch.optim.Adam(model.parameters(), lr)
    for ep in range(epochs):
        perm = torch.randperm(len(users))
        tot = 0.0
        for i in range(0, len(users), bs):
            idx = perm[i:i + bs]
            iv = model.item_vecs(text)
            logits = model.train_scores([hists[j] for j in idx.tolist()], iv, prof[idx])
            loss = F.cross_entropy(logits, targets[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"  [alpharec] epoch {ep} loss {tot:.2f}")
    return model


from .eval import cand_feats, cat_ids


def build_ranker_samples(retrievers, users, n_neg=30, cand_k=20):
    """리트리버들의 top-K ∪ 랜덤 neg 로 랭커 학습 후보 세트 구성."""
    hstu, ann, model_ar, text, prof, nbrs, popv, cats, plum = retrievers
    samples = []
    with torch.no_grad():
        for i in range(0, len(users), 128):
            chunk = users[i:i + 128]
            (it, ac, mk), _ = _seq_batch(chunk, SEQ_LEN)
            tops = hstu.retrieve(it, ac, mk, cand_k).indices.tolist()
            hists = [u["events"][:-1] for u in chunk]
            iv = model_ar.item_vecs(text)
            ar = AnnIndex(); ar.build(iv)
            ar_tops = ar.retrieve_merged(hists, model_ar, iv, prof[i:i + len(chunk)], cand_k)
            p_tops = plum.retrieve(hists, cand_k)
            gr_tops = [[c for c, _s in __import__("recsys_mvp.models.graph", fromlist=["retrieve"]).retrieve(nbrs, h)[:cand_k]] for h in hists]
            for b, u in enumerate(chunk):
                pos = u["events"][-1]["item"]
                merged = list(dict.fromkeys(tops[b] + ar_tops[b] + gr_tops[b] + p_tops[b]))
                seen = set(merged)
                cands = merged[:cand_k * 2]            # 리트리버 순위 순서로 자른다
                if pos not in cands:
                    cands.append(pos)
                while len(cands) < min(cand_k + n_neg, hstu.n_items):
                    c = int(np.random.randint(hstu.n_items))
                    if c not in seen:
                        seen.add(c); cands.append(c)
                samples.append({"events": u["events"][:-1], "cands": cands, "pos": cands.index(pos),
                                "feats": cand_feats(cands, tops[b], ar_tops[b], gr_tops[b], p_tops[b], popv, u["events"][:-1], cats).tolist()})
    return samples


def train_ranker(ranker, samples, epochs=3, lr=3e-3, bs=64, pseudo=None, kd_w=0.3):
    opt = torch.optim.Adam(ranker.parameters(), lr, weight_decay=1e-4)
    for ep in range(epochs):
        perm = torch.randperm(len(samples))
        tot = 0.0
        for i in range(0, len(samples), bs):
            idx = perm[i:i + bs]
            batch = [samples[j] for j in idx]          # 에폭마다 섞는다
            it, ac, mk = encode_batch([s["events"] for s in batch], SEQ_LEN)
            cids = torch.tensor([s["cands"] for s in batch])
            pos = torch.tensor([s["pos"] for s in batch])
            feats = torch.tensor([s["feats"] for s in batch], dtype=torch.float32)
            h = ranker.user_state(it, ac, mk)
            scores = ranker.score_candidates(h, mk, cids, feats)
            loss = F.cross_entropy(scores, pos)
            if pseudo is not None:  # KL( aux || FM pseudo-label ), ExFM-lite
                aux = F.log_softmax(ranker.aux_scores(h, mk, cids), dim=-1)
                tgt = pseudo[idx].to(aux.device)
                loss = loss + kd_w * F.kl_div(aux, tgt, reduction="batchmean")
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"  [ranker] epoch {ep} loss {tot:.2f}")
    return ranker


SEQ_LEN = 64
def run_pipeline(n_users=300, n_items=500, epochs=3, use_kd=False, seed=0, out="artifacts",
                 source="sim", seq_len=64, train_ratio=1.0, ranker_epochs=None,
                 n_retr_users=None, **load_kw):
    """n_retr_users: 리트리버만 일부 유저로 학습하고 랭커 샘플은 train_u 전체에서
    뽑을 때 사용 — 랭커 데이터 효과를 분리 측정."""
    ranker_epochs = ranker_epochs or epochs
    global SEQ_LEN
    SEQ_LEN = seq_len
    torch.manual_seed(seed); np.random.seed(seed)
    if source == "sim":
        print("== simulate ==")
        users, items, _ = simulate(n_users, n_items, seed=seed)
    elif source == "amazon":
        print("== load HF amazon ==")
        from .data_hf import load_amazon
        users, items, _ = load_amazon(seed=seed, **load_kw)
    elif source == "cej":
        print("== load CEJ lakehouse ==")
        from .data_cej import load_cej
        users, items, _ = load_cej(seed=seed, **load_kw)
    else:
        print("== load LGE catalog+personas ==")
        from .data_lge import load_lge
        users, items, _ = load_lge(seed=seed, **load_kw)
    n_items = len(items)
    cut = int(len(users) * train_ratio)  # 유저 분할: 학습/평가 유저를 갈라 기억 효과 제거
    train_u, eval_u = users[:cut], users[cut:] if cut < len(users) else users
    print(f"  train users={len(train_u)} eval users={len(eval_u)}")
    store = InteractionStore(eval_u)
    text = torch.tensor(np.stack([i["text_emb"] for i in items]), dtype=torch.float32)
    prof_tr = torch.tensor(np.stack([u["profile"] for u in train_u]), dtype=torch.float32)
    prof = torch.tensor(np.stack([u["profile"] for u in eval_u]), dtype=torch.float32)

    print("== retrievers ==")
    retr_u = train_u[:n_retr_users] if n_retr_users else train_u
    print(f"  retriever users={len(retr_u)} ranker users={len(train_u)}")
    hstu = HstuRetriever(n_items); hstu.attach_text(text)
    hstu = train_seq_model(hstu, retr_u, epochs, label="hstu")
    ar = train_alpharec(AlphaRec(n_items, items[0]["text_emb"].shape[0]), retr_u, items, epochs)
    nbrs = build_neighbors(retr_u, items)
    cats = cat_ids(items)
    plum = PlumRetriever(n_items).fit(retr_u, items)  # 이력→커뮤니티 검색
    ann = AnnIndex()
    with torch.no_grad():
        ann.build(ar.item_vecs(text))  # 블루-그린: 새 테이블 완성 후 swap

    print("== ranker ==")
    from .eval import pop_vector
    samples = build_ranker_samples((hstu, ann, ar, text, prof_tr, nbrs, pop_vector(items), cats, plum), train_u)
    ranker = UnifiedRanker(n_items); ranker.attach_text(text)
    pseudo = None
    if use_kd:
        print("== FM + distill ==")
        fm = HstuRetriever(n_items, d=128, n_interest=8); fm.attach_text(text)
        fm = train_seq_model(fm, train_u, epochs, label="fm")
        pseudo = distill_ranker(fm, samples, text, prof_tr, seq_len=SEQ_LEN)
    train_ranker(ranker, samples, ranker_epochs, pseudo=pseudo)

    torch.save({"hstu": hstu.state_dict(), "ar": ar.state_dict(), "ranker": ranker.state_dict(),
                    "text": text, "item_meta": items, "actions": list(ACTIONS), "plum": plum.state()}, f"{out}.pt")
    with open(f"{out}_nbrs.json", "w") as f:
        json.dump({str(k): v for k, v in nbrs.items()}, f)
    return {"users": eval_u, "items": items, "store": store,
            "hstu": hstu, "ar": ar, "ann": ann, "nbrs": nbrs, "ranker": ranker, "text": text, "prof": prof, "plum": plum}


if __name__ == "__main__":
    import sys
    run_pipeline(use_kd="--kd" in sys.argv)
