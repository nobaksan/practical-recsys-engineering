import sys, json
sys.path.insert(0, '.')
import numpy as np, torch
from recsys_mvp.data_lge import load_lge
from recsys_mvp.data import InteractionStore
from recsys_mvp.eval import evaluate
from recsys_mvp.models.hstu import HstuRetriever
from recsys_mvp.models.alpharec import AlphaRec, AnnIndex
from recsys_mvp.models.ranker import UnifiedRanker
from recsys_mvp.models.plum import PlumRetriever
from sentence_transformers import CrossEncoder

ck = torch.load('artifacts_lge.pt', weights_only=False)
items = ck["item_meta"]
users, _, _ = load_lge('data/lge_sitemap_product-detail-list.xml', n_personas=40000,
                       max_users=40000, seed=7, texts_path='data/lge_product_texts.json')
eval_u = users[int(len(users)*0.8):]
hstu = HstuRetriever(len(items)); hstu.attach_text(ck["text"]); hstu.load_state_dict(ck["hstu"]); hstu.eval()
ar = AlphaRec(len(items), ck["text"].shape[1]); ar.load_state_dict(ck["ar"]); ar.eval()
ranker = UnifiedRanker(len(items)); ranker.attach_text(ck["text"]); ranker.load_state_dict(ck["ranker"]); ranker.eval()
ann = AnnIndex(); ann.build(ar.item_vecs(ck["text"]))
nbrs = {int(k): v for k, v in json.load(open('artifacts_lge_nbrs.json')).items()}
plum = PlumRetriever(len(items)); plum.load_state(ck["plum"], items)
rr = CrossEncoder('artifacts_ft_reranker_ctx')
b = {"users": eval_u, "items": items, "store": InteractionStore(eval_u),
     "hstu": hstu, "ar": ar, "ann": ann, "nbrs": nbrs, "ranker": ranker,
     "text": ck["text"],
     "prof": torch.tensor(np.stack([u["profile"] for u in eval_u]), dtype=torch.float32),
     "plum": plum}
r = evaluate(b, seq_len=24, bge_rerank=600, rerank_model=rr, rerank_ctx=True,
             rerank_fuse=[0.2, 0.4, 0.6, 0.8])
for k, v in r.items():
    if k in ("merged", "ranked", "bge_rerank") or k.startswith("fuse"):
        print(f'{k:12s} R@3={v["R@3"]:.3f} R@10={v["R@10"]:.3f} R@50={v["R@50"]:.3f} MRR={v["MRR"]:.3f}', flush=True)
print("DONE")
