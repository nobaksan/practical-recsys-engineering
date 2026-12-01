"""액션 어휘 복원 확인 — set_action_vocab() 이 hstu.encode_batch 가 쓰는 사전까지 바꾸는가.

실행:  cd 실행_환경/전지면 && ../.venv/bin/python scripts/ch12_action_vocab_check.py
serving.py 의 startup 은 load_lge 를 부르지 않고 set_action_vocab(ckpt["actions"]) 만 부른다.
"""
import sys

sys.path.insert(0, ".")
import torch

import recsys_mvp.data as D
import recsys_mvp.models.hstu as H

ck = torch.load("artifacts_lge.pt", weights_only=False)
D.set_action_vocab(ck["actions"])
ev = [{"item": 1, "action": a} for a in ("view", "compare", "cart", "purchase", "chat")]
print("체크포인트 actions:", ck["actions"])
print("data.ACTION_IDX 크기:", len(D.ACTION_IDX), " hstu 모듈의 ACTION_IDX 크기:", len(H.ACTION_IDX))
print("encode_batch 액션 번호 (view, compare, cart, purchase, chat):", H.encode_batch([ev], 5)[1].tolist()[0])
print("같은 사전 객체인가:", D.ACTION_IDX is H.ACTION_IDX)
