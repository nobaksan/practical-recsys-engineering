import sys, json
sys.path.insert(0, '.')
import numpy as np
import torch
from recsys_mvp.data_lge import load_lge
from recsys_mvp.data import InteractionStore
from recsys_mvp.eval import evaluate, merge_candidates
from recsys_mvp.models.hstu import HstuRetriever
from recsys_mvp.models.alpharec import AlphaRec, AnnIndex
from recsys_mvp.models.ranker import UnifiedRanker
from recsys_mvp.models.plum import PlumRetriever
from recsys_mvp.models.graph import retrieve as g_ret
from recsys_mvp.models.hstu import encode_batch

ck = torch.load('artifacts_lge.pt', weights_only=False)
items = ck["item_meta"]; n_items = len(items)
users, _, _ = load_lge('data/lge_sitemap_product-detail-list.xml', n_personas=40000,
                       max_users=40000, seed=7, texts_path='data/lge_product_texts.json')
cut = int(len(users) * 0.8)
train_u, eval_u = users[:cut], users[cut:]
print(f'train={len(train_u)} eval={len(eval_u)}')

hstu = HstuRetriever(n_items); hstu.attach_text(ck["text"]); hstu.load_state_dict(ck["hstu"]); hstu.eval()
ar = AlphaRec(n_items, ck["text"].shape[1]); ar.load_state_dict(ck["ar"]); ar.eval()
ranker = UnifiedRanker(n_items); ranker.attach_text(ck["text"]); ranker.load_state_dict(ck["ranker"]); ranker.eval()
ann = AnnIndex(); ann.build(ar.item_vecs(ck["text"]))
nbrs = {int(k): v for k, v in json.load(open('artifacts_lge_nbrs.json')).items()}
plum = PlumRetriever(n_items); plum.load_state(ck["plum"], items)
name = {i["id"]: i.get("name", i["sku"]) for i in items}
prof_t = torch.tensor(np.stack([u["profile"] for u in train_u]), dtype=torch.float32)

def merged_of(us, store):
    store_ = InteractionStore(us)
    out, hists = [], []
    with torch.no_grad():
        for i in range(0, len(us), 128):
            ch = us[i:i + 128]
            hs = [store_.batch.get(u["uid"], []) for u in ch]
            it, ac, mk = encode_batch(hs, 24)
            th = hstu.retrieve(it, ac, mk, 30).indices.tolist()
            ta = ann.retrieve_merged(hs, ar, ar.item_vecs(ck["text"]),
                                     torch.tensor(np.stack([u["profile"] for u in ch]), dtype=torch.float32), 30)
            tp = plum.retrieve(hs, 30)
            for b in range(len(ch)):
                tg = [c for c, _ in g_ret(nbrs, hs[b], 30)]
                out.append(merge_candidates(th[b], ta[b], tg, tp[b]))
                hists.append(hs[b])
    return out, hists

# --- FT 데이터: 학습 유저 2,500명의 병합 후보 ---
S = 2000
cands, hists = merged_of(train_u[:S], None)
rng = np.random.default_rng(0)
qs, ds, ys = [], [], []
for u, c, h in zip(train_u[:S], cands, hists):
    q = " ".join(f'{e["action"]} {e.get("surface","")} {name.get(e["item"],"")}'.strip() for e in h[-3:])
    pos = u["events"][-1]["item"]
    negs = [x for x in c if x != pos][:8]
    qs += [q] * (1 + len(negs)); ds.append(name[pos]); ys.append(1.0)
    for x in negs:
        ds.append(name[x]); ys.append(0.0)
print(f'pairs={len(qs)}')

from sentence_transformers import CrossEncoder
rr = CrossEncoder('BAAI/bge-reranker-v2-m3')
dev = "cpu"
rr.model.to(dev); rr.model.train()
enc = rr.tokenizer(qs, ds, truncation=True, max_length=64)
ids, att = enc["input_ids"], enc["attention_mask"]
yt = torch.tensor(ys)
opt = torch.optim.AdamW(rr.model.parameters(), lr=2e-5)
BS = 96
import time; t0 = time.time()
for ep in range(1):
    perm = torch.randperm(len(yt))
    tot = 0.0
    for i in range(0, len(yt), BS):
        idx = perm[i:i + BS].tolist()
        bi = [ids[j] for j in idx]; ba = [att[j] for j in idx]
        L = max(len(x) for x in bi)
        pi = torch.zeros(len(idx), L, dtype=torch.long); pa = torch.zeros(len(idx), L, dtype=torch.long)
        for j, (a, b_) in enumerate(zip(bi, ba)):
            pi[j, :len(a)] = torch.tensor(a); pa[j, :len(b_)] = torch.tensor(b_)
        batch = {"input_ids": pi.to(dev), "attention_mask": pa.to(dev)}
        logits = rr.model(**batch).logits.squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt[idx].to(dev))
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item()
        if (i // BS) % 50 == 0:
            print(f"step {i//BS} loss {tot/(i//BS+1):.4f} {time.time()-t0:.0f}s", flush=True)
rr.model.eval(); rr.model.to("cpu")

store = InteractionStore(eval_u)
b = {"users": eval_u, "items": items, "store": store, "hstu": hstu, "ar": ar, "ann": ann,
     "nbrs": nbrs, "ranker": ranker, "text": ck["text"],
     "prof": torch.tensor(np.stack([u["profile"] for u in eval_u]), dtype=torch.float32), "plum": plum}
print("=== 베이스 리랭커 (600명) ===")
r = evaluate(b, seq_len=24, bge_rerank=600)
for k in ("merged", "ranked", "bge_rerank"):
    v = r[k]; print(f'{k:12s} R@3={v["R@3"]:.3f} R@10={v["R@10"]:.3f} R@50={v["R@50"]:.3f} MRR={v["MRR"]:.3f}')
print("=== 파인튜닝 리랭커 (600명) ===")
r = evaluate(b, seq_len=24, bge_rerank=600, rerank_model=rr, rerank_ctx=True, rerank_blend=0.5)
for k in ("merged", "ranked", "bge_rerank", "bge_blend"):
    v = r[k]; print(f'{k:12s} R@3={v["R@3"]:.3f} R@10={v["R@10"]:.3f} R@50={v["R@50"]:.3f} MRR={v["MRR"]:.3f}')
rr.save("artifacts_ft_reranker_ctx")
print("DONE")
