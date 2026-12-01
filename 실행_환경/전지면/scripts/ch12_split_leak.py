"""12장 — 같은 모델(artifacts_lge.pt, 시드 7)을 세 가지 평가 조건으로 다시 잰다.

  A. 미본 유저, 정답 직전 이력만 입력        (run_final.py 와 같은 조건 — 재현 확인)
  B. 미본 유저, 정답 이벤트까지 입력에 섞임   (원천 구현이 겪은 정답 누수 버그 재현)
  C. 학습 유저 6,135명, leave-last-out        (유저 분할 없이 잰 경우)
  D. 미본 유저, 프로필 벡터에서 정답을 뺀 경우 (load_lge 의 profile 이 정답 이벤트까지 평균한다)

실행:  cd 실행_환경/전지면 && ../.venv/bin/python scripts/ch12_split_leak.py
학습은 하지 않는다. recsys_mvp 코드는 고치지 않고 입력만 바꿔 evaluate() 를 부른다.
"""
import json
import sys
import time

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

t0 = time.time()
ck = torch.load("artifacts_lge.pt", weights_only=False)
items, text = ck["item_meta"], ck["text"]
n = len(items)
users, _, _ = load_lge("data/lge_sitemap_product-detail-list.xml", n_personas=40000, max_users=40000,
                       seed=7, texts_path="data/lge_product_texts.json")
set_action_vocab(ck["actions"])  # load_lge 가 먼저 어휘를 등록해야 hstu.encode_batch 에도 반영된다
cut = int(len(users) * 0.8)
train_u, eval_u = users[:cut], users[cut:]
ref = json.load(open("../검증_근거/final_eval.json"))
assert [u["uid"] for u in eval_u] == ref["eval_uids"]

hstu = HstuRetriever(n); hstu.attach_text(text); hstu.load_state_dict(ck["hstu"]); hstu.eval()
ar = AlphaRec(n, text.shape[1]); ar.load_state_dict(ck["ar"]); ar.eval()
ranker = UnifiedRanker(n); ranker.attach_text(text); ranker.load_state_dict(ck["ranker"]); ranker.eval()
ann = AnnIndex(); ann.build(ar.item_vecs(text).detach())
nbrs = {int(k): v for k, v in json.load(open("artifacts_lge_nbrs.json")).items()}
plum = PlumRetriever(n); plum.load_state(ck["plum"], items)


def prof_of(us):
    return torch.tensor(np.stack([u["profile"] for u in us]), dtype=torch.float32)


def bundle(us, store, prof):
    return {"users": us, "items": items, "store": store, "hstu": hstu, "ar": ar, "ann": ann,
            "nbrs": nbrs, "ranker": ranker, "text": text, "prof": prof, "plum": plum}


def show(title, res):
    print(title)
    for k in ("pop", "hstu", "alpharec", "graph", "plum", "merged", "ranked"):
        v = res[k]
        print(f"  {k:9s} R@3={v['R@3']:.3f} R@10={v['R@10']:.3f} R@50={v['R@50']:.3f} MRR={v['MRR']:.3f}"
              f"  member={v['by_member']}")


print(f"평가 유저 {len(eval_u):,}명 — final_eval.json 의 eval_uids 와 동일 확인")
show("== A. 미본 유저, 정답 직전 이력 (run_final 조건) ==",
     evaluate(bundle(eval_u, InteractionStore(eval_u), prof_of(eval_u)), seq_len=24))

leak = InteractionStore(eval_u)
for u in eval_u:  # batch+live 병합을 그대로 입력으로 쓰면 live 에 있던 정답이 이력에 들어간다
    leak.batch[u["uid"]] = leak.history(u["uid"])
show("== B. 미본 유저, 정답 이벤트가 입력에 섞인 경우 (누수 재현) ==",
     evaluate(bundle(eval_u, leak, prof_of(eval_u)), seq_len=24))

seen = train_u[:len(eval_u)]
show(f"== C. 학습 유저 {len(seen):,}명, leave-last-out (모델이 이 유저들의 정답으로 학습됨) ==",
     evaluate(bundle(seen, InteractionStore(seen), prof_of(seen)), seq_len=24))

emb = text.numpy()


def clean_profile(u):  # load_lge 와 같은 식이되 정답(마지막 이벤트)을 뺀 이력으로 계산
    evs = u["events"][:-1]
    liked = [e["item"] for e in evs if e["action"] in ("cart", "checkout", "purchase", "wishlist")]
    return emb[liked].mean(0) if liked else emb[[e["item"] for e in evs]].mean(0)


diff = np.mean([not np.allclose(clean_profile(u), u["profile"]) for u in eval_u])
print(f"정답을 빼면 프로필 벡터가 달라지는 평가 유저 비율 {diff:.3f}")
prof_clean = torch.tensor(np.stack([clean_profile(u) for u in eval_u]), dtype=torch.float32)
show("== D. 미본 유저, 정답을 뺀 프로필 (모델은 그대로) ==",
     evaluate(bundle(eval_u, InteractionStore(eval_u), prof_clean), seq_len=24))
print(f"total {time.time() - t0:.0f}s")
