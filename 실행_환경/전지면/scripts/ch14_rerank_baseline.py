"""14장 — 원천 기록의 리랭커 표가 쓴 '첫 600명' 서브셋에서 병합·랭커 기준선을 다시 잰다.

evaluate(bge_rerank=600) 은 bge_rerank·fuse 목록만 첫 600명으로 채우고 merged·ranked 는
평가 유저 전원으로 채운다(recall_mrr 의 n = 목록 길이). 같은 600명에서의 기준선을 따로 구한다.
실행:  cd 실행_환경/전지면 && ../.venv/bin/python scripts/ch14_rerank_baseline.py
"""
import json
import sys

sys.path.insert(0, ".")
import numpy as np
import torch

from recsys_mvp.data import InteractionStore, set_action_vocab
from recsys_mvp.data_lge import load_lge
from recsys_mvp.eval import evaluate
from recsys_mvp.models.alpharec import AlphaRec, AnnIndex
from recsys_mvp.models.hstu import HstuRetriever
from recsys_mvp.models.plum import PlumRetriever
from recsys_mvp.models.ranker import UnifiedRanker

ck = torch.load("artifacts_lge.pt", weights_only=False)
items, text = ck["item_meta"], ck["text"]
n = len(items)
users, _, _ = load_lge("data/lge_sitemap_product-detail-list.xml", n_personas=40000, max_users=40000,
                       seed=7, texts_path="data/lge_product_texts.json")
set_action_vocab(ck["actions"])
eval_u = users[int(len(users) * 0.8):]
assert [u["uid"] for u in eval_u] == json.load(open("../검증_근거/final_eval.json"))["eval_uids"]
hstu = HstuRetriever(n); hstu.attach_text(text); hstu.load_state_dict(ck["hstu"]); hstu.eval()
ar = AlphaRec(n, text.shape[1]); ar.load_state_dict(ck["ar"]); ar.eval()
ranker = UnifiedRanker(n); ranker.attach_text(text); ranker.load_state_dict(ck["ranker"]); ranker.eval()
ann = AnnIndex(); ann.build(ar.item_vecs(text).detach())
nbrs = {int(k): v for k, v in json.load(open("artifacts_lge_nbrs.json")).items()}
plum = PlumRetriever(n); plum.load_state(ck["plum"], items)
for title, us in (("평가 유저 전원", eval_u), ("첫 600명", eval_u[:600])):
    prof = torch.tensor(np.stack([u["profile"] for u in us]), dtype=torch.float32)
    r = evaluate({"users": us, "items": items, "store": InteractionStore(us), "hstu": hstu, "ar": ar,
                  "ann": ann, "nbrs": nbrs, "ranker": ranker, "text": text, "prof": prof, "plum": plum},
                 seq_len=24)
    print(f"== {title} {len(us):,}명 ==")
    for k in ("hstu", "merged", "ranked"):
        v = r[k]
        print(f"  {k:7s} R@3={v['R@3']:.3f} R@10={v['R@10']:.3f} R@50={v['R@50']:.3f} MRR={v['MRR']:.3f}")
