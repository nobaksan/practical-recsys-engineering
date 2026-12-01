"""local-travel 장소 데이터 + PlaceHybridRec 회귀 테스트."""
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
    retrieve_top_k,
)


def test_load_local_travel_places():
    places = load_local_travel_places()
    assert len(places) == 10415
    p0 = places[0]
    for key in ("id", "title", "kind", "category", "sido", "sigungu", "region", "text"):
        assert key in p0 and p0[key] is not None
    assert p0["id"] == 0 and places[-1]["id"] == len(places) - 1


def test_no_leakage_and_long_tail():
    places = load_local_travel_places()
    train_users, eval_users, meta = simulate_place_journeys(places, n_users=300, seed=7)
    cold_set = meta["cold_set"]
    assert len(cold_set) > 0
    for u in train_users:
        for ev in u["events"]:
            assert ev["item"] not in cold_set
    for u in eval_users:
        for ev in u["events"][:-1]:
            assert ev["item"] not in cold_set
    assert any(u["is_cold_target"] for u in eval_users)


def test_place_hybrid_cold_coverage_and_region_filter():
    places = load_local_travel_places()
    text_emb = torch.from_numpy(build_place_text_embeddings(places, dim=32, seed=7))
    train_users, eval_users, meta = simulate_place_journeys(places, n_users=250, seed=7)
    adj, u_item_adj, item_deg = build_bipartite_norm_adj(train_users, len(places))

    model = PlaceHybridRec(text_emb, u_item_adj, d=32, n_layers=2)
    with torch.no_grad():
        _, item_vecs = model.propagate(adj)
        u_vecs = model.infer_user_vecs(eval_users[:5], item_vecs)

    # 콜드 POI(차수 0)도 유한한 비영 벡터를 가진다
    cold_id = next(iter(meta["cold_set"]))
    assert item_deg[cold_id].item() == 0.0
    assert torch.isfinite(item_vecs[cold_id]).all()
    assert item_vecs[cold_id].norm().item() > 0.0

    # 지역 필터 적용 시 해당 시군구 장소만 반환된다
    target_region = "서울 종로구"
    allowed = [p["id"] for p in places if p["region"] == target_region]
    recs = retrieve_top_k(u_vecs[0], item_vecs, k=10, allowed_ids=allowed)
    assert len(recs) == 10
    assert all(places[pid]["region"] == target_region for pid in recs)


def test_place_hybrid_training_reduces_loss():
    places = load_local_travel_places()[:500]
    text_emb = torch.from_numpy(build_place_text_embeddings(places, dim=16, seed=1))
    train_users, _, _ = simulate_place_journeys(places, n_users=80, seed=1)
    adj, u_item_adj, _ = build_bipartite_norm_adj(train_users, len(places))

    model = PlaceHybridRec(text_emb, u_item_adj, d=16, n_layers=2)
    g_model = GraphOnlyRec(len(train_users), len(places), d=16, n_layers=2)
    pairs = torch.tensor([(ui, e["item"]) for ui, u in enumerate(train_users) for e in u["events"]], dtype=torch.long)

    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(4):
        u_v, i_v = model.propagate(adj)
        loss = model.infonce_loss(u_v, i_v, pairs[:64, 0], pairs[:64, 1])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]
    u_g, i_g = g_model.propagate(adj)
    assert u_g.shape == (len(train_users), 16) and i_g.shape == (len(places), 16)
