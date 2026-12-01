import os

import numpy as np
import torch
import torch.nn.functional as F

from recsys_mvp.common import slot_max
from recsys_mvp.data import InteractionStore, simulate
from recsys_mvp.eval import merge_candidates
from recsys_mvp.models.graph import build_neighbors, retrieve as graph_retrieve
from recsys_mvp.kd import distill_ranker


def test_slot_max_picks_best_slot():
    slots = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    item = torch.tensor([[[0.0, 1.0]]])
    assert slot_max(slots, item).item() > 0.99


def test_merge_candidates_dedupes_and_orders():
    assert merge_candidates([1, 2, 3], [3, 4], k=10) == [1, 2, 3, 4]


def test_graph_type_quota():
    users, items, _ = simulate(60, 200, seed=1)
    nbrs = build_neighbors(users, items, top_m=20, type_quota=0.4)
    for iid, lst in nbrs.items():
        types = [t for _nb, _s, t in lst]
        assert max(types.count(t) for t in set(types)) <= int(20 * 0.4) + 1


def test_interaction_store_merges_batch_and_live():
    users, _, _ = simulate(10, 100, seed=2)
    store = InteractionStore(users)
    uid = users[0]["uid"]
    store.append_live(uid, {"item": 1, "action": "click", "surface": "feed", "ts": 999})
    hist = store.history(uid)
    keys = [(e["item"], e["action"]) for e in hist]
    assert hist[-1]["item"] == 1 and len(keys) == len(set(keys))


def test_cold_item_path():
    """학습에 없던 아이템도 text_emb → MLP 로 같은 공간에 표현된다."""
    from recsys_mvp.models.alpharec import AlphaRec
    ar = AlphaRec(n_items=200, text_dim=32)
    emb = torch.randn(5, 32)
    v = ar.item_vecs(emb)
    assert v.shape == (5, 64) and torch.isfinite(v).all()


def test_pseudo_label_is_distribution():
    users, items, _ = simulate(8, 64, seed=3)
    from recsys_mvp.models.hstu import HstuRetriever
    fm = HstuRetriever(64, d=32)
    samples = [{"events": u["events"][:-1], "cands": list(range(20)), "pos": 0} for u in users[:8]]
    text = torch.zeros(64, 32); prof = torch.zeros(8, 32)
    pl = distill_ranker(fm, samples, text, prof)
    assert torch.allclose(pl.sum(-1), torch.ones(8), atol=1e-5)


CEJ_CSV = "/Users/nobaksan/workspace/book/실전_데이터_레이크하우스/실행_환경/실측_데이터/bronze/cej/raw_events/events_20261107.csv"


def test_cej_adapter_normalizes_journey():
    """CEJ 로드: 유저 시퀀스 정렬·액션 어휘·아이템 메타·holdout 누수 방지."""
    import os
    import pytest
    if not os.path.exists(CEJ_CSV):
        pytest.skip("CEJ 데이터 없음")
    pytest.importorskip("pandas")
    from recsys_mvp.data import ACTION_IDX, ACTIONS
    from recsys_mvp.data_cej import load_cej
    users, items, _ = load_cej(CEJ_CSV, min_len=3)
    assert len(users) > 1000 and len(items) == 14
    for a in ("view", "compare", "cart", "checkout", "purchase"):
        assert a in ACTION_IDX
    for u in users[:200]:
        ts = [e["ts"] for e in u["events"]]
        assert ts == sorted(ts)
        assert all(e["action"] in ACTION_IDX and e["item"] < 14 for e in u["events"])
        assert all(e["surface"] for e in u["events"])
    # SESSION_START 등 SKU 없는 이벤트는 시퀀스에 없어야 함
    assert all(e["item"] is not None for u in users[:200] for e in u["events"])
    # holdout 누수: 평가가 쓰는 batch 이력은 마지막 이벤트를 제외해야 함
    store = InteractionStore(users)
    u = users[0]
    assert len(store.batch[u["uid"]]) == len(u["events"]) - 1
    assert store.batch[u["uid"]][-1] != u["events"][-1]


LGE_SITEMAP = os.path.join(os.path.dirname(__file__), "..", "data", "lge_sitemap_product-detail-list.xml")


def test_lge_catalog_and_personas():
    """lge.co.kr 사이트맵 파싱 → 실제 카탈로그, 페르소나 시퀀스 생성."""
    import os
    from recsys_mvp.data_lge import load_lge, parse_catalog
    if not os.path.exists(LGE_SITEMAP):
        import pytest; pytest.skip("LGE 사이트맵 없음")
    cat = parse_catalog(LGE_SITEMAP)
    assert len(cat) > 4000 and len({c["cat"] for c in cat}) > 30
    users, items, _ = load_lge(LGE_SITEMAP, n_personas=300, seed=2)
    assert all(all(e["action"] in ("view", "compare", "cart", "checkout", "purchase", "wishlist", "chat", "service")
                   and e["item"] < len(items) for e in u["events"]) for u in users)
    assert {u["persona"] for u in users} and any(u["member"] for u in users)


def test_end_to_end_pipeline():
    """전체: 시뮬 → 학습 → 색인 → 랭커 → 평가. 랭킹 결과가 인기도 베이스라인보다 나아야 함."""
    from recsys_mvp.eval import evaluate
    from recsys_mvp.train import run_pipeline
    bundle = run_pipeline(n_users=120, n_items=200, epochs=2, seed=7, out="/tmp/recsys_test_artifacts")
    res = evaluate(bundle)
    r_rank = res["ranked"]["R@10"]
    r_pop = res["pop"]["R@10"]
    print(f"\nranked R@10={r_rank:.3f} pop R@10={r_pop:.3f}")
    assert r_rank > r_pop
    assert 0 < r_rank <= 1.0


def test_set_action_vocab_reaches_importing_modules():
    """서빙이 체크포인트 어휘를 복원하면 HSTU 인코더도 같은 번호를 써야 한다."""
    from recsys_mvp import data
    from recsys_mvp.models import hstu
    before = list(data.ACTIONS)
    data.register_actions(["view", "compare", "cart"])
    data.set_action_vocab(list(reversed(data.ACTIONS)))
    try:
        assert hstu.ACTION_IDX is data.ACTION_IDX
        assert hstu.ACTION_IDX["view"] == data.ACTIONS.index("view")
    finally:
        data.set_action_vocab(before)


def test_lge_profile_excludes_holdout():
    """프로필에 정답(마지막 이벤트)이 섞이면 AlphaRec 평가가 부풀려진다."""
    import os
    import numpy as np
    import pytest
    from recsys_mvp.data_lge import load_lge
    path = "data/lge_sitemap_product-detail-list.xml"
    if not os.path.exists(path):
        pytest.skip("사이트맵 없음")
    users, items, _ = load_lge(path, n_personas=400, seed=3)
    emb = np.stack([i["text_emb"] for i in items])
    for u in users[:50]:
        past = u["events"][:-1]
        liked = [e["item"] for e in past if e["action"] in ("cart", "checkout", "purchase", "wishlist")]
        want = emb[liked].mean(0) if liked else emb[[e["item"] for e in past]].mean(0)
        assert np.allclose(u["profile"], want, atol=1e-5)
