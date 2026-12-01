"""FastAPI 서빙: InteractionStore(배치+실시간) → 3 리트리버 → dedupe → 통합 랭커 → top-N.

원본의 "추천 서버(CPU) ↔ GPU 모델 서버" 분리는 로컬 MVP 라 프로세스 경계로만 표현 —
retriever 단계(CPU 유사)와 ranker 단계(무거운 추론 유사)를 함수로 나눴다.
"""
import json
import os

import numpy as np
import torch
from fastapi import FastAPI

from .data import InteractionStore, simulate
from .eval import cand_feats, cat_ids, merge_candidates, pop_vector
from .models.alpharec import AlphaRec, AnnIndex
from .models.graph import retrieve as graph_retrieve
from .models.hstu import HstuRetriever, encode_batch
from .models.ranker import UnifiedRanker

app = FastAPI()
B = {}


@app.on_event("startup")
def load():
    ckpt = torch.load(os.environ.get("ARTIFACTS", "artifacts.pt"), weights_only=False)
    if "actions" in ckpt:  # 학습 시점 어휘 순서 복원 — 임베딩 인덱스 정합성
        from .data import set_action_vocab
        set_action_vocab(ckpt["actions"])
    items = ckpt["item_meta"]
    n_items = len(items)
    users, _, _ = simulate(0, n_items)  # 빈 시뮬 — 이력은 /ingest 로 주입 가능
    B.update(items=items, store=InteractionStore([]), n_items=n_items,
             text=ckpt["text"], nbrs={int(k): v for k, v in
                                      json.load(open(os.environ.get("NBRS", "artifacts_nbrs.json"))).items()})
    B["hstu"] = HstuRetriever(n_items); B["hstu"].attach_text(ckpt["text"])
    B["hstu"].load_state_dict(ckpt["hstu"]); B["hstu"].eval()
    B["ar"] = AlphaRec(n_items, ckpt["text"].shape[1]); B["ar"].load_state_dict(ckpt["ar"]); B["ar"].eval()
    B["ranker"] = UnifiedRanker(n_items); B["ranker"].attach_text(ckpt["text"])
    B["ranker"].load_state_dict(ckpt["ranker"]); B["ranker"].eval()
    B["ann"] = AnnIndex(); B["ann"].build(B["ar"].item_vecs(B["text"]))
    B["plum"] = None
    if "plum" in ckpt:
        from .models.plum import PlumRetriever
        B["plum"] = PlumRetriever(n_items); B["plum"].load_state(ckpt["plum"], items)
    B["prof"] = torch.zeros(1, B["text"].shape[1])


def _recommend(uid: int, k: int = 10, cand_k: int = 30, profile=None):
    hist = B["store"].history(uid)
    if not hist:
        return {"items": [], "note": "no history"}
    it, ac, mk = encode_batch([hist], 64)
    with torch.no_grad():
        tops_h = B["hstu"].retrieve(it, ac, mk, cand_k).indices[0].tolist()
        pr = torch.tensor(profile, dtype=torch.float32).unsqueeze(0) if profile is not None else B["prof"]
        tops_a = B["ann"].retrieve_merged([hist], B["ar"], B["ar"].item_vecs(B["text"]), pr, cand_k)[0]
        tops_g = [c for c, _ in graph_retrieve(B["nbrs"], hist, cand_k)]
        tops_p = B["plum"].retrieve([hist], cand_k)[0] if B["plum"] else []
        merged = merge_candidates(tops_h, tops_a, tops_g, tops_p)
        h = B["ranker"].user_state(it, ac, mk)
        f = cand_feats(merged, tops_h, tops_a, tops_g, tops_p, pop_vector(B["items"]), hist, cat_ids(B["items"])).unsqueeze(0)
        sc = B["ranker"].score_candidates(h, mk, torch.tensor([merged]), f)[0]
        order = sc.argsort(descending=True).tolist()
        ranked = [merged[j] for j in order]
    src = {c: [n for n, tops in (("hstu", tops_h), ("alpharec", tops_a), ("graph", tops_g), ("plum", tops_p)) if c in tops] for c in ranked[:k]}
    return {"items": [{"item": c, "via": src[c]} for c in ranked[:k]]}


@app.get("/recommend")
def recommend(user_id: int, k: int = 10):
    return _recommend(user_id, k)


@app.post("/ingest/{user_id}")
def ingest(user_id: int, event: dict):
    """실시간 인터랙션 적재 (Dexter 상응)."""
    B["store"].append_live(user_id, event)
    return {"ok": True}
