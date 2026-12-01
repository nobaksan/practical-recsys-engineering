"""오프라인 평가: holdout 다음 아이템 기준 Recall@K / MRR, 지면(surface)별 집계.

원본의 "지면별 ABT 누적 표"에 상응 — 모델별 강점 지면이 다른지 확인한다.
비교군: 인기도 베이스라인 / 리트리버 단독 / 병합 / 병합+랭킹.
"""
from collections import defaultdict

import numpy as np
import torch

from .data import ITEM_TYPES
from .models.alpharec import AnnIndex
from .models.graph import retrieve as graph_retrieve
from .models.hstu import encode_batch


def merge_candidates(*lists, k=60):
    seen, out = set(), []
    for lst in lists:
        for c in lst:
            if c not in seen:
                seen.add(c); out.append(c)
    return out[:k]


def pop_vector(items):
    p = torch.tensor([i["pop"] for i in items], dtype=torch.float32)
    return p / p.max().clamp(min=1e-8)


N_FEATS = 11


def cat_ids(items):
    """아이템 메타의 type → 카테고리 id 배열."""
    m = {}
    for it in items:
        t = it.get("type") or it.get("category") or ""
        if t not in m:
            m[t] = len(m)
        it["_cat_id"] = m[t]
    return [it["_cat_id"] for it in items]


def cand_feats(cands, tops_h, tops_a, tops_g, tops_p, popv, hist=None, item_cat=None):
    """후보별 피처 (C,11): 4개 리트리버 순위 신호·포함 수·인기도·이력 내 존재/
    빈도·최근성·퍼널 심층·이력 카테고리 친화도."""
    def sig(lst, c, k=30):
        return 1.0 - lst.index(c) / k if c in lst else 0.0
    pos_of, cnt_of, last_act, cat_cnt = {}, {}, {}, {}
    if hist:
        for i, e in enumerate(hist):
            pos_of[e["item"]] = len(hist) - i  # 끝에서 거리 (1=마지막)
            cnt_of[e["item"]] = cnt_of.get(e["item"], 0) + 1
            last_act[e["item"]] = e["action"]
            if item_cat is not None:
                k_ = item_cat[e["item"]]
                cat_cnt[k_] = cat_cnt.get(k_, 0) + 1
    out = []
    for c in cands:
        h_s, a_s, g_s, p_s = sig(tops_h, c), sig(tops_a, c), sig(tops_g, c), sig(tops_p, c)
        out.append([h_s, a_s, g_s, p_s, (h_s > 0) + (a_s > 0) + (g_s > 0) + (p_s > 0), float(popv[c]),
                    float(c in pos_of), min(cnt_of.get(c, 0), 5) / 5,
                    1.0 / pos_of.get(c, 64),
                    float(last_act.get(c) in ("cart", "checkout", "purchase")),
                    cat_cnt.get(item_cat[c], 0) / max(len(hist or [1]), 1)
                    if item_cat is not None else 0.0])
    return torch.tensor(out, dtype=torch.float32)


def evaluate(bundle, cand_k=30, seq_len=64, holdout_action=None, bge_rerank=0,
             rerank_model="BAAI/bge-reranker-v2-m3", rerank_ctx=False,
             rerank_blend=None, rerank_fuse=None):
    """bge_rerank=N 시 첫 N명에 대해 병합 상위 20 후보를 rerank_model 로 재정렬.
    rerank_ctx=True 면 쿼리에 액션·지면 맥락을 넣는다 (파인튜닝 쿼리 포맷과 일치시킬 것).
    rerank_blend=w 면 w*리랭커점수 + (1-w)*병합순위 신호로 재정렬한 'bge_blend' 도 추가.
    rerank_fuse=[w,...] 면 각 w 에 대해 w*리랭커점수 + (1-w)*학습랭커점수(정규화)로
    상위 20 후보를 재정렬한 'fuse@w' 목록을 추가 — 후기 점수 퓨전 실험."""
    """holdout(각 유저의 마지막 행동) 대상으로 Recall/MRR + 지면별 분해.

    holdout_action 지정 시(예: "purchase") 마지막 해당 액션 이벤트가 정답 —
    그 이전 이력만 입력(구매 전환 예측 평가).
    """
    users, items = bundle["users"], bundle["items"]
    store, nbrs = bundle["store"], bundle["nbrs"]
    hstu, ar, ann, ranker = bundle["hstu"], bundle["ar"], bundle["ann"], bundle["ranker"]
    plum = bundle.get("plum")
    text, prof = bundle["text"], bundle["prof"]
    if holdout_action:
        users2, prof2, hists2, lives2 = [], [], {}, {}
        for i, u in enumerate(users):
            idx = [j for j, e in enumerate(u["events"]) if e["action"] == holdout_action]
            if not idx or idx[-1] < 2:
                continue
            hists2[u["uid"]] = u["events"][:idx[-1]]
            lives2[u["uid"]] = [u["events"][idx[-1]]]
            users2.append(dict(u, events=u["events"][:idx[-1] + 1])); prof2.append(prof[i])
        if users2:
            users, prof = users2, torch.stack(prof2)
            store = type(store)([]); store.batch = hists2; store.live = lives2
        print(f"  holdout={holdout_action}: {len(users)}명")
    hstu.eval(); ar.eval(); ranker.eval()
    type_by_id = {i["id"]: i["type"] for i in items}
    pop = np.argsort([-i["pop"] for i in items])[:cand_k]
    popv = pop_vector(items)
    cats = cat_ids(items)

    def recall_mrr(ranked_lists):
        r3 = r10 = r50 = mrr = 0.0
        per = defaultdict(lambda: [0.0, 0.0, 0])
        for u, ranked in zip(users, ranked_lists):
            pos = u["events"][-1]["item"]
            t = u["events"][-1]["surface"]
            hit10 = pos in ranked[:10]
            r3 += pos in ranked[:3]
            r10 += hit10; per[t][0] += hit10; per[t][2] += 1
            if pos in ranked[:50]:
                r50 += 1; mrr += 1.0 / (ranked[:50].index(pos) + 1)
        n = len(ranked_lists)  # bge_rerank 는 N명 서브셋만 채워진다
        memb = defaultdict(lambda: [0.0, 0])
        for u, ranked in zip(users, ranked_lists):
            k = "member" if u.get("member") else "guest"
            memb[k][0] += u["events"][-1]["item"] in ranked[:10]
            memb[k][1] += 1
        return {"R@3": r3 / n, "R@10": r10 / n, "R@50": r50 / n, "MRR": mrr / n,
                "by_surface": {s: v[0] / max(1, v[2]) for s, v in per.items()},
                "by_member": {s: round(v[0] / max(1, v[1]), 3) for s, v in memb.items() if v[1]}}

    lists = {"pop": [list(pop) for _ in users], "hstu": [], "alpharec": [], "graph": [],
             "plum": [], "merged": [], "ranked": []}
    rr = None
    if bge_rerank:
        from sentence_transformers import CrossEncoder
        rr = rerank_model if not isinstance(rerank_model, str) else CrossEncoder(
            rerank_model, trust_remote_code=True)
        lists["bge_rerank"] = []
        if rerank_blend is not None:
            lists["bge_blend"] = []
        for w in (rerank_fuse or []):
            lists[f"fuse@{w}"] = []
        name_of = {i["id"]: i.get("name", i.get("sku", str(i["id"]))) for i in items}
    with torch.no_grad():
        for i in range(0, len(users), 128):
            chunk = users[i:i + 128]
            hists = [store.batch.get(u["uid"], []) for u in chunk]  # holdout(정답) 제외 — 누수 방지
            it, ac, mk = encode_batch(hists, seq_len)
            tops_h = hstu.retrieve(it, ac, mk, cand_k).indices.tolist()
            tops_a = ann.retrieve_merged(hists, ar, ar.item_vecs(text), prof[i:i + len(chunk)], cand_k)
            h = ranker.user_state(it, ac, mk)
            tops_p = plum.retrieve(hists, cand_k) if plum else [[]] * len(chunk)
            for b, u in enumerate(chunk):
                tops_g = [c for c, _ in graph_retrieve(nbrs, hists[b], cand_k)]
                lists["hstu"].append(tops_h[b]); lists["alpharec"].append(tops_a[b]); lists["graph"].append(tops_g)
                lists["plum"].append(tops_p[b])
                merged = merge_candidates(tops_h[b], tops_a[b], tops_g, tops_p[b])
                lists["merged"].append(merged)
                cids = torch.tensor([merged])
                f = cand_feats(merged, tops_h[b], tops_a[b], tops_g, tops_p[b], popv, hists[b], cats).unsqueeze(0)
                sc = ranker.score_candidates(h[b:b + 1], mk[b:b + 1], cids, f)[0]
                order = sc.argsort(descending=True).tolist()
                lists["ranked"].append([merged[j] for j in order])
                if rr is not None and len(lists["bge_rerank"]) < bge_rerank:
                    if rerank_ctx:
                        q = " ".join(f'{e["action"]} {e.get("surface", "")} '
                                     f'{name_of.get(e["item"], "")}'.strip()
                                     for e in hists[b][-3:])
                    else:
                        q = " ".join(name_of.get(e["item"], "")
                                     for e in hists[b][-3:])
                    top = merged[:20]
                    rs = np.asarray(rr.predict([(q, name_of.get(c, ""))
                                                for c in top]))
                    o = np.argsort(-rs).tolist()
                    lists["bge_rerank"].append([top[j] for j in o] + merged[20:])
                    if rerank_blend is not None:
                        s = (rs - rs.mean()) / (rs.std() + 1e-9)
                        pos = np.array([1.0 - j / len(top) for j in range(len(top))])
                        bs = rerank_blend * s + (1 - rerank_blend) * pos
                        ob = np.argsort(-bs).tolist()
                        lists["bge_blend"].append([top[j] for j in ob] + merged[20:])
                    for w in (rerank_fuse or []):
                        sc20 = sc[:len(top)].numpy()
                        rk = (sc20 - sc20.mean()) / (sc20.std() + 1e-9)
                        s = (rs - rs.mean()) / (rs.std() + 1e-9)
                        bs = w * s + (1 - w) * rk
                        ob = np.argsort(-bs).tolist()
                        lists[f"fuse@{w}"].append([top[j] for j in ob] + merged[20:])
    return {k: recall_mrr(v) for k, v in lists.items()}


if __name__ == "__main__":
    from .train import run_pipeline
    bundle = run_pipeline(n_users=200, n_items=400, epochs=2)
    res = evaluate(bundle)
    for k, v in res.items():
        print(f"{k:9s} R@10={v['R@10']:.3f} R@50={v['R@50']:.3f} MRR={v['MRR']:.3f} 지면별={ {s: round(x,2) for s,x in v['by_surface'].items()} }")
