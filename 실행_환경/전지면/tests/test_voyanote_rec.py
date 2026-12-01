"""보야노트 공유 랭커·다중 지면·결정적 CBF 회귀 테스트."""
import random

from recsys_mvp.data_local_travel import load_local_travel_places
from recsys_mvp.voyanote_rec import (
    assemble_home_surfaces,
    build_cbf_neighbors,
    enrich_runtime_attrs,
    preset_weights,
    rank_surface,
)


def test_preset_weights_zero_sum():
    for p in (None, "WITH_KIDS", "RAINY_DAY", "HALF_DAY_WALK", "FREE", "VALUE_MEAL"):
        w = preset_weights(p)
        assert abs(sum(w.values()) - 1.0) < 1e-6
        assert all(v >= 0.0 for v in w.values())


def test_home_surfaces_dedupe_and_night_rule():
    places = enrich_runtime_attrs(load_local_travel_places()[:800])
    ask_day = {"sido": "서울", "sigungu": "종로구", "preset": "WITH_KIDS", "budget": "H4", "hour": 11, "rainy": False}
    rails = assemble_home_surfaces(places, ask_day, recent_ids=[0, 1, 2, 3, 4], saved_ids=[2, 3, 5, 6, 7])
    top3 = rails[0]["cards"]
    assert len(top3) <= 3
    assert len({c["kind"] for c in top3}) == len(top3)

    shown = [c["place_id"] for r in rails for c in r["cards"]]
    assert len(shown) == len(set(shown))

    ask_night = {**ask_day, "hour": 23}
    cands = [(p, "RADIUS") for p in places if p["sido"] == "서울"]
    night_cards, _ = rank_surface(places, cands, ask_night, "HOME_CONTEXT", surface_max=500)
    assert all(c["hours_state"] != "UNKNOWN" for c in night_cards)


def test_cbf_neighbors_bitwise_deterministic():
    places = enrich_runtime_attrs(load_local_travel_places()[:250])
    shuffled = list(places)
    random.Random(99).shuffle(shuffled)
    nbrs_a, terms_a = build_cbf_neighbors(places, k=15)
    nbrs_b, terms_b = build_cbf_neighbors(shuffled, k=15)
    assert terms_a == terms_b
    assert nbrs_a == nbrs_b
