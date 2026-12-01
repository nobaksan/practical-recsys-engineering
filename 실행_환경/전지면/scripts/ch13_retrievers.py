"""13장 — 학습된 리트리버 넷(artifacts_lge.pt, 시드 7)의 후보 목록을 들여다본다.

  1. 모델 크기(파라미터 수)
  2. 리트리버마다 후보를 50개씩 냈을 때의 R@50 (run_final 은 리트리버당 30개)
  3. 후보 회수: 정답이 각 리트리버 상위 30, 병합 목록(최대 60), 네 목록의 합집합에 드는 비율과
     한 리트리버만 찾은 정답 수
  4. 콜드 유저(정답 직전 이력 3개 이하)에서 정답을 뺀 프로필로 잰 AlphaRec

실행:  cd 실행_환경/전지면 && ../.venv/bin/python scripts/ch13_retrievers.py
"""
import json
import sys

sys.path.insert(0, ".")
import numpy as np
import torch

from recsys_mvp.data import InteractionStore, set_action_vocab
from recsys_mvp.data_lge import load_lge
from recsys_mvp.eval import evaluate, merge_candidates
from recsys_mvp.models.alpharec import AlphaRec, AnnIndex
from recsys_mvp.models.graph import retrieve as graph_retrieve
from recsys_mvp.models.hstu import HstuRetriever, encode_batch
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
prof = torch.tensor(np.stack([u["profile"] for u in eval_u]), dtype=torch.float32)

print("== 1. 파라미터 수 ==")
for name, sd in (("hstu", ck["hstu"]), ("alpharec", ck["ar"]), ("ranker", ck["ranker"])):
    print(f"  {name:9s} {sum(v.numel() for v in sd.values()):,}")
print(f"  graph     이웃 목록 {len(nbrs):,}개 아이템, 아이템당 평균 {np.mean([len(v) for v in nbrs.values()]):.1f}개")
print(f"  plum      커뮤니티 {ck['plum']['c'].shape[0]}개 × 아이템 {ck['plum']['s'].shape[1]:,}")

b = {"users": eval_u, "items": items, "store": InteractionStore(eval_u), "hstu": hstu, "ar": ar, "ann": ann,
     "nbrs": nbrs, "ranker": ranker, "text": text, "prof": prof, "plum": plum}
r50 = evaluate(b, cand_k=50, seq_len=24)
print("== 2. 리트리버당 후보 50개일 때 R@50 (cand_k=50; 병합·랭커 줄은 피처 척도가 달라 생략) ==")
for k in ("hstu", "alpharec", "graph", "plum"):
    print(f"  {k:9s} R@10={r50[k]['R@10']:.3f} R@50={r50[k]['R@50']:.3f}")

print("== 3. 후보 회수 (리트리버당 30개, run_final 과 같은 조건) ==")
store = InteractionStore(eval_u)
hit = {k: 0 for k in ("hstu", "alpharec", "graph", "plum", "merged", "union")}
only = {k: 0 for k in ("hstu", "alpharec", "graph", "plum")}
mlen = []
with torch.no_grad():
    for i in range(0, len(eval_u), 128):
        chunk = eval_u[i:i + 128]
        hists = [store.batch[u["uid"]] for u in chunk]
        it, ac, mk = encode_batch(hists, 24)
        th = hstu.retrieve(it, ac, mk, 30).indices.tolist()
        ta = ann.retrieve_merged(hists, ar, ar.item_vecs(text), prof[i:i + len(chunk)], 30)
        tp = plum.retrieve(hists, 30)
        for j, u in enumerate(chunk):
            tg = [c for c, _ in graph_retrieve(nbrs, hists[j], 30)]
            lists = {"hstu": th[j], "alpharec": ta[j], "graph": tg, "plum": tp[j]}
            merged = merge_candidates(th[j], ta[j], tg, tp[j])
            mlen.append(len(merged))
            pos = u["events"][-1]["item"]
            found = [k for k, v in lists.items() if pos in v]
            for k in found:
                hit[k] += 1
            if len(found) == 1:
                only[found[0]] += 1
            hit["merged"] += pos in merged
            hit["union"] += bool(found)
N = len(eval_u)
print(f"  병합 목록 길이 평균 {np.mean(mlen):.1f} (최대 60)")
for k, v in hit.items():
    print(f"  정답 포함 {k:9s} {v:,} ({v / N:.3f})")
print("  그 리트리버만 찾은 정답: " + " ".join(f"{k}={v:,}" for k, v in only.items()))

emb = text.numpy()


def clean_profile(u):
    evs = u["events"][:-1]
    liked = [e["item"] for e in evs if e["action"] in ("cart", "checkout", "purchase", "wishlist")]
    return emb[liked].mean(0) if liked else emb[[e["item"] for e in evs]].mean(0)


keep = [i for i, u in enumerate(eval_u) if len(store.batch[u["uid"]]) <= 3]
cold = [eval_u[i] for i in keep]
print(f"== 4. 콜드 유저 {len(cold):,}명, AlphaRec 프로필 비교 ==")
for title, p in (("원래 프로필(정답 포함)", prof[keep]),
                 ("정답을 뺀 프로필", torch.tensor(np.stack([clean_profile(u) for u in cold]), dtype=torch.float32))):
    rc = evaluate({**b, "users": cold, "store": InteractionStore(cold), "prof": p}, seq_len=24)
    print(f"  {title}: alpharec R@10={rc['alpharec']['R@10']:.3f}  hstu R@10={rc['hstu']['R@10']:.3f}"
          f"  merged R@50={rc['merged']['R@50']:.3f}")
