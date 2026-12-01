"""local-travel 실제 한국 장소 데이터(10,415건) 기반 AirSPACE Hybrid 추천 실험.

비교군:
  1. GraphOnlyRec (POISAGE/ID-LightGCN 대역): 학습 이력 없는 콜드 POI 커버리지 0
  2. TextOnlyRec (순수 LLM 텍스트 임베딩 대역): 콜드 POI 100% 커버, 잠재 협업 의도 한계
  3. PlaceHybridRec (AirSPACE Hybrid: 텍스트 투영 + LightGCN + InfoNCE): 둘의 결합

평가 슬라이스:
  - 전체 평가 유저 (All)
  - 콜드 POI 정답 (Cold POI: 학습 이력 0건)
  - 잠재 테마 정답 (Latent Theme: 텍스트 외 공동방문 의도)
  - 지역 사전 필터 적용 (Region Filter: 정답 시군구/시도로 후보 축소 후 검색)
"""
import math
import time

import numpy as np
import torch

from recsys_mvp.data_local_travel import (
    build_place_text_embeddings,
    load_local_travel_places,
    simulate_place_journeys,
)
from recsys_mvp.models.place_hybrid import (
    GraphOnlyRec,
    PlaceHybridRec,
    build_bipartite_norm_adj,
    compute_user_interaction_features,
    retrieve_top_k,
)


def _train_contrastive(model, adj, train_users, epochs=18, bs=512, lr=4e-3, seed=42):
    torch.manual_seed(seed)
    pairs = []
    for u_idx, u in enumerate(train_users):
        for ev in u["events"]:
            pairs.append((u_idx, ev["item"]))
    pairs_t = torch.tensor(pairs, dtype=torch.long)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    for ep in range(epochs):
        perm = torch.randperm(len(pairs_t))
        tot_loss = 0.0
        steps = 0
        for i in range(0, len(pairs_t), bs):
            batch = pairs_t[perm[i : i + bs]]
            if len(batch) < 2:
                continue
            u_vecs, i_vecs = model.propagate(adj)
            loss = model.infonce_loss(u_vecs, i_vecs, batch[:, 0], batch[:, 1])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            steps += 1
        if ep in (0, epochs // 2, epochs - 1):
            print(f"  [{model.__class__.__name__}] epoch {ep:02d} loss {tot_loss / max(steps, 1):.4f}")


def _metrics_for_recs(recs_list, targets):
    n = len(targets)
    if n == 0:
        return {"n": 0, "r10": 0.0, "r20": 0.0, "ndcg10": 0.0, "mrr": 0.0, "shown_cov": 0}
    r10 = r20 = ndcg10 = mrr = 0.0
    shown = set()
    for recs, tgt in zip(recs_list, targets):
        shown.update(recs[:10])
        if tgt in recs[:10]:
            r10 += 1.0
            rank = recs.index(tgt) + 1
            ndcg10 += 1.0 / math.log2(rank + 1)
        if tgt in recs[:20]:
            r20 += 1.0
        if tgt in recs:
            mrr += 1.0 / (recs.index(tgt) + 1)
    return {
        "n": n,
        "r10": r10 / n,
        "r20": r20 / n,
        "ndcg10": ndcg10 / n,
        "mrr": mrr / n,
        "shown_cov": len(shown),
    }


def eval_model_slices(name, user_vecs, item_vecs, eval_users, places, valid_mask=None, region_index=None):
    all_recs, region_recs, targets = [], [], []
    region_pool_sizes = []
    for idx, u in enumerate(eval_users):
        hist_ids = {e["item"] for e in u["events"][:-1]}
        tgt = u["events"][-1]["item"]
        targets.append(tgt)

        recs = retrieve_top_k(user_vecs[idx], item_vecs, k=20, exclude_ids=hist_ids, valid_mask=valid_mask)
        all_recs.append(recs)

        if region_index is not None:
            r_key = places[tgt]["region"]
            allowed = region_index[r_key]
            region_pool_sizes.append(len(allowed))
            r_recs = retrieve_top_k(
                user_vecs[idx], item_vecs, k=20, exclude_ids=hist_ids, allowed_ids=allowed, valid_mask=valid_mask
            )
            region_recs.append(r_recs)

    res = {"all": _metrics_for_recs(all_recs, targets)}
    for slice_name, pred in [
        ("cold", lambda u: u["is_cold_target"]),
        ("latent", lambda u: u["is_latent_target"]),
        ("cross_region", lambda u: u["is_cross_region"]),
    ]:
        idxs = [i for i, u in enumerate(eval_users) if pred(u)]
        res[slice_name] = _metrics_for_recs([all_recs[i] for i in idxs], [targets[i] for i in idxs])

    if region_index is not None:
        res["region_filter"] = _metrics_for_recs(region_recs, targets)
        res["avg_region_pool"] = sum(region_pool_sizes) / max(len(region_pool_sizes), 1)
    return res


def run_experiment(seed=42):
    t0 = time.time()
    places = load_local_travel_places()
    text_np = build_place_text_embeddings(places, dim=64, seed=seed)
    text_t = torch.from_numpy(text_np)
    train_users, eval_users, meta = simulate_place_journeys(places, n_users=2500, seed=seed)
    adj, u_item_adj, item_deg = build_bipartite_norm_adj(train_users, len(places))
    fb_score, ctx_score = compute_user_interaction_features(places, train_users)

    region_index = {}
    for p in places:
        region_index.setdefault(p["region"], []).append(p["id"])

    n_warm_graph = int((item_deg > 0).sum().item())
    print(f"=== local-travel 데이터 요약 ===")
    print(f"총 장소: {len(places):,}건 | 시군구: {len(region_index)}개 | 학습 유저: {len(train_users):,}명 | 평가 유저: {len(eval_users):,}명")
    print(f"롱테일 분할: head={meta['n_head']:,} / warm={meta['n_warm']:,} / cold={meta['n_cold']:,} (그래프 활성 노드={n_warm_graph:,})")
    print(f"피드백 스코어 비영(non-zero): {int((fb_score > 0).sum()):,}건 | 카테고리 컨텍스트 수: {len(ctx_score)}")

    # 1. TextOnlyRec (순수 텍스트 임베딩)
    text_only_user_vecs = []
    for u in eval_users:
        ids = [e["item"] for e in u["events"][:-1]]
        text_only_user_vecs.append(text_t[ids].mean(0))
    text_only_user_vecs = torch.stack(text_only_user_vecs, dim=0)

    # 2. GraphOnlyRec (POISAGE/ID-LightGCN)
    g_model = GraphOnlyRec(len(train_users), len(places), d=64, n_layers=2, tau=0.12)
    print("\n=== GraphOnlyRec 학습 ===")
    _train_contrastive(g_model, adj, train_users, epochs=18, seed=seed)
    with torch.no_grad():
        _, g_items = g_model.propagate(adj)
        g_u_vecs, g_masked_items = g_model.infer_user_vecs(eval_users, g_items, item_deg)
        g_valid_mask = item_deg > 0

    # 3. PlaceHybridRec (AirSPACE LLM + LightGCN + InfoNCE)
    h_model = PlaceHybridRec(text_t, u_item_adj, d=64, n_layers=2, tau=0.12)
    print("\n=== PlaceHybridRec 학습 ===")
    _train_contrastive(h_model, adj, train_users, epochs=18, seed=seed)
    with torch.no_grad():
        _, h_items = h_model.propagate(adj)
        h_u_vecs = h_model.infer_user_vecs(eval_users, h_items)

    results = {
        "GraphOnly": (n_warm_graph, eval_model_slices("GraphOnly", g_u_vecs, g_masked_items, eval_users, places, g_valid_mask, region_index)),
        "TextOnly": (len(places), eval_model_slices("TextOnly", text_only_user_vecs, text_t, eval_users, places, None, region_index)),
        "PlaceHybrid": (len(places), eval_model_slices("PlaceHybrid", h_u_vecs, h_items, eval_users, places, None, region_index)),
    }

    print("\n=== 전체 및 슬라이스별 성능 비교 ===")
    print(f"{'모델':<12} {'유효카탈로그':>10} {'All R@10':>9} {'All R@20':>9} {'All NDCG@10':>12} {'Cold R@10':>10} {'Latent R@10':>12} {'CrossReg R@10':>14}")
    for mname, (cat_cov, r) in results.items():
        print(
            f"{mname:<12} {cat_cov:>10,} "
            f"{r['all']['r10']:>9.4f} {r['all']['r20']:>9.4f} {r['all']['ndcg10']:>12.4f} "
            f"{r['cold']['r10']:>10.4f} {r['latent']['r10']:>12.4f} {r['cross_region']['r10']:>14.4f}"
        )

    print("\n=== 지역(시군구) 사전 필터 적용 시 ===")
    avg_pool = results["PlaceHybrid"][1]["avg_region_pool"]
    print(f"후보 축소: {len(places):,}건 -> 평균 {avg_pool:.1f}건 ({avg_pool / len(places) * 100:.2f}%)")
    print(f"{'모델':<12} {'Filter R@10':>12} {'Filter NDCG@10':>15} {'Filter MRR':>12}")
    for mname, (_, r) in results.items():
        rf = r["region_filter"]
        print(f"{mname:<12} {rf['r10']:>12.4f} {rf['ndcg10']:>15.4f} {rf['mrr']:>12.4f}")

    print(f"\n슬라이스 표본 수: All={results['PlaceHybrid'][1]['all']['n']}, "
          f"Cold={results['PlaceHybrid'][1]['cold']['n']}, "
          f"Latent={results['PlaceHybrid'][1]['latent']['n']}, "
          f"CrossRegion={results['PlaceHybrid'][1]['cross_region']['n']}")
    print(f"총 실행 시간: {time.time() - t0:.2f}s")
    return results


if __name__ == "__main__":
    run_experiment()
