"""15장 — 같은 데이터, 같은 평가로 2015 년식(미미박스) 대 2025 년식(전지면).

run_final.py 와 같은 설정으로 LG 데이터를 다시 만들고, 평가 유저 목록이 final_eval.json 과
같은지 먼저 확인한다. 그다음 10장의 Mahout 정의 CF 와 집계 마트를 이 데이터에 돌려
같은 leave-last-out 지표(R@3·R@10·R@50·MRR)로 잰다.

배치 시스템답게 DataModel 에는 학습 유저 전체 이력 + 평가 유저의 정답 직전까지 이력을 넣는다
(매일 밤 모든 회원의 그날까지 행동으로 마트를 다시 만들던 방식).

실행:  ../.venv/bin/python compare_2015.py
"""
import json
import os

import numpy as np
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(".."))
from memebox_lab.cf import DataModel, item_based, item_similarity, user_based  # noqa: E402
from recsys_mvp.data_lge import load_lge  # noqa: E402

# 미미박스 rate 와 같은 발상 — 깊은 행동일수록 큰 암묵 평점
RATE = {"view": 1.0, "compare": 1.5, "chat": 1.5, "wishlist": 2.0, "cart": 2.5, "checkout": 3.0,
        "purchase": 5.0, "service": 1.0, "skip": 0.3}


def metrics(lists, targets):
    r = defaultdict(float)
    for lst, t in zip(lists, targets):
        r["R@3"] += t in lst[:3]; r["R@10"] += t in lst[:10]; r["R@50"] += t in lst[:50]
        if t in lst[:50]:
            r["MRR"] += 1 / (lst[:50].index(t) + 1)
    return {k: v / len(targets) for k, v in r.items()}


def neural(eval_u, items_now, new_idx):
    """run_final 이 저장한 아티팩트로 2025 년식 파이프라인을 다시 세워 같은 유저에게 평가한다."""
    import torch
    from recsys_mvp.data import InteractionStore, set_action_vocab
    from recsys_mvp.eval import evaluate
    from recsys_mvp.models.alpharec import AlphaRec, AnnIndex
    from recsys_mvp.models.hstu import HstuRetriever
    from recsys_mvp.models.plum import PlumRetriever
    from recsys_mvp.models.ranker import UnifiedRanker
    ck = torch.load("artifacts_lge.pt", weights_only=False)
    set_action_vocab(ck["actions"])
    items, text, n = ck["item_meta"], ck["text"], len(ck["item_meta"])
    hstu = HstuRetriever(n); hstu.attach_text(text); hstu.load_state_dict(ck["hstu"])
    ar = AlphaRec(n, text.shape[1]); ar.load_state_dict(ck["ar"])
    rk = UnifiedRanker(n); rk.attach_text(text); rk.load_state_dict(ck["ranker"])
    plum = PlumRetriever(n); plum.load_state(ck["plum"], items)
    ann = AnnIndex()
    with torch.no_grad():
        ann.build(ar.item_vecs(text))
    nbrs = {int(k): v for k, v in json.load(open("artifacts_lge_nbrs.json")).items()}
    prof = torch.tensor(np.stack([u["profile"] for u in eval_u]), dtype=torch.float32)
    base = {"items": items, "nbrs": nbrs, "hstu": hstu, "ar": ar, "ann": ann, "ranker": rk,
            "plum": plum, "text": text}
    full = evaluate({**base, "users": eval_u, "store": InteractionStore(eval_u), "prof": prof}, seq_len=24)
    sub = [eval_u[b] for b in new_idx]
    part = evaluate({**base, "users": sub, "store": InteractionStore(sub), "prof": prof[new_idx]}, seq_len=24)
    keep = ("R@3", "R@10", "R@50", "MRR")
    return ({k: {m: v[m] for m in keep} for k, v in full.items()},
            {k: {m: v[m] for m in keep} for k, v in part.items()})


def main():
    t0 = time.time()
    ref = json.load(open("../검증_근거/final_eval.json"))
    cfg = {k: v for k, v in ref["config"].items() if k not in ("source", "epochs", "seq_len", "ranker_epochs",
                                                               "train_ratio", "out", "emb_model")}
    users, items, _ = load_lge(**cfg)
    cut = int(len(users) * 0.8)
    train_u, eval_u = users[:cut], users[cut:]
    assert [u["uid"] for u in eval_u] == ref["eval_uids"], "평가 유저가 run_final 과 다르다"
    hists = [u["events"][:-1] for u in eval_u]
    targets = [u["events"][-1]["item"] for u in eval_u]
    in_hist = sum(t in {e["item"] for e in h} for t, h in zip(targets, hists)) / len(targets)
    print(f"학습 {len(train_u):,} · 평가 {len(eval_u):,}명 (run_final 과 동일 확인) · "
          f"정답이 이미 이력에 있는 비율 {in_hist:.3f}")

    # ---- DataModel: (유저, 상품, rate 합)
    pref = defaultdict(float)
    for u in train_u:
        for e in u["events"]:
            pref[(u["uid"], e["item"])] += RATE.get(e["action"], 1.0)
    for u, h in zip(eval_u, hists):
        for e in h:
            pref[(u["uid"], e["item"])] += RATE.get(e["action"], 1.0)
    dm = DataModel([(u, i, v) for (u, i), v in pref.items()])
    ev = [u["uid"] for u in eval_u]

    pop = [i for i, _ in Counter(e["item"] for u in train_u for e in u["events"]).most_common(200)]
    # 세션 공동출현: 같은 유저 이력에서 3칸 이내에 같이 나온 상품 (연관 딜 마트)
    co = defaultdict(Counter)
    for u in train_u:
        s = [e["item"] for e in u["events"]]
        for a in range(len(s)):
            for b in range(a + 1, min(a + 4, len(s))):
                if s[a] != s[b]:
                    co[s[a]][s[b]] += 1; co[s[b]][s[a]] += 1
    rel = {i: [j for j, _ in c.most_common(20)] for i, c in co.items()}

    lists = {}
    lists["인기(전체)"] = [[i for i in pop if i not in {e["item"] for e in h}] for h in hists]
    lists["인기(본 상품 포함)"] = [pop for _ in hists]
    rr = []
    for h in hists:
        recent = list(dict.fromkeys(e["item"] for e in reversed(h)))[:5]
        out, have = [], set(recent)
        for j in range(20):
            for d in recent:
                lst = rel.get(d, [])
                if j < len(lst) and lst[j] not in have:
                    have.add(lst[j]); out.append(lst[j])
        rr.append(out)
    lists["최근 본 상품의 연관 상품"] = rr

    S = None
    runs = {
        "유저CF 피어슨≥0.8": lambda: user_based(dm, "pearson", 0.8, how_many=50, users=ev, block=256),
        "유저CF 타니모토≥0.5": lambda: user_based(dm, "tanimoto", 0.5, how_many=50, users=ev, block=256),
        "아이템CF 비중심 코사인": lambda: item_based(dm, "cosine", how_many=50, users=ev),
        "보정: 아이템CF LLR·유사도 합": lambda: item_based(dm, "llr", how_many=50, users=ev, boolean=True),
    }
    for name, fn in runs.items():
        t = time.time()
        recs, st = fn()
        lists[name] = [[i for i, _ in recs.get(u, [])] for u in ev]
        print(f"  {name}: {time.time() - t:.0f}s {st}")

    # 마트 병합: 연관 → 보정 아이템CF → 인기 (본 상품 제외, 원본 규칙)
    order = ["최근 본 상품의 연관 상품", "보정: 아이템CF LLR·유사도 합", "인기(전체)"]
    merged = []
    for b in range(len(ev)):
        out, have = [], set()
        for j in range(50):
            for o in order:
                lst = lists[o][b]
                if j < len(lst) and lst[j] not in have and len(out) < 50:
                    have.add(lst[j]); out.append(lst[j])
        merged.append(out)
    lists["마트 병합(라운드 로빈)"] = merged
    # 원본 검색홈의 첫 슬롯 '내가 검색해서 본 상품'(최근 본 상품) + 마트 병합
    lists["최근 본 상품 슬롯 + 마트 병합"] = [
        (list(dict.fromkeys(e["item"] for e in reversed(h))) + [x for x in m if x not in {e["item"] for e in h}])[:50]
        for h, m in zip(hists, merged)]

    res = {k: metrics(v, targets) for k, v in lists.items()}
    print(f"\n{'방법':<30}{'R@3':>7}{'R@10':>7}{'R@50':>7}{'MRR':>7}")
    for k, v in res.items():
        pad = 30 - sum(2 if ord(c) > 0x2E80 else 1 for c in k) + len(k)
        print(f"{k:<{pad}}{v['R@3']:>7.3f}{v['R@10']:>7.3f}{v['R@50']:>7.3f}{v['MRR']:>7.3f}")
    print("\n(같은 평가 유저, run_final 결과)")
    for k in ("pop", "hstu", "graph", "merged", "ranked"):
        v = ref["all"][k]
        print(f"  {k:<10}{v['R@3']:>7.3f}{v['R@10']:>7.3f}{v['R@50']:>7.3f}{v['MRR']:>7.3f}")
    new_idx = [b for b, (t, h) in enumerate(zip(targets, hists)) if t not in {e["item"] for e in h}]
    res_new = {k: metrics([v[b] for b in new_idx], [targets[b] for b in new_idx]) for k, v in lists.items()}
    nn_all, nn_new = neural(eval_u, items, new_idx)
    print(f"\n== 정답이 '처음 보는 상품'인 유저만 ({len(new_idx):,}명) ==")
    for k, v in {**res_new, **{f"[2025] {k}": v for k, v in nn_new.items()}}.items():
        pad = 30 - sum(2 if ord(c) > 0x2E80 else 1 for c in k) + len(k)
        print(f"{k:<{pad}}{v['R@3']:>7.3f}{v['R@10']:>7.3f}{v['R@50']:>7.3f}{v['MRR']:>7.3f}")
    print("\n(재구성 확인: 아티팩트로 다시 잰 전체 유저 R@10 — run_final 과 같아야 한다)")
    for k in ("hstu", "merged", "ranked"):
        print(f"  {k:<10}{nn_all[k]['R@10']:.3f} vs {ref['all'][k]['R@10']:.3f}")
    json.dump({"in_hist": in_hist, "n_new": len(new_idx), "results": res, "results_new": res_new,
               "neural_new": nn_new}, open("../검증_근거/15장_2015대2025.json", "w"),
              ensure_ascii=False, indent=1)
    print(f"총 {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
