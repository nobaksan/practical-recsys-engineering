"""보야노트(voyanote.com) 공유 랭커·다중 지면·결정적 CBF 이웃 실측 실행 스크립트."""
import time

from recsys_mvp.data_local_travel import load_local_travel_places
from recsys_mvp.voyanote_rec import (
    assemble_home_surfaces,
    build_cbf_neighbors,
    enrich_runtime_attrs,
    rank_surface,
)


def run():
    t0 = time.time()
    raw_places = load_local_travel_places()
    places = enrich_runtime_attrs(raw_places)

    ask_day = {"sido": "서울", "sigungu": "종로구", "preset": "WITH_KIDS", "budget": "H4", "hour": 11, "rainy": False}
    ask_night = {**ask_day, "hour": 22}

    recent_ids = [0, 12, 25, 40, 55, 88]
    saved_ids = [5, 12, 33, 77, 101, 144, 200]
    rails = assemble_home_surfaces(places, ask_day, recent_ids, saved_ids)

    print("=== 보야노트 홈 다중 지면 조립 실측 (서울 종로구 · 아이랑 · 4시간 · 11:00) ===")
    all_shown = []
    for r in rails:
        titles = [f"{c['title']}[{c['kind']}/{c['via']}]({c['score']:.3f})" for c in r["cards"][:3]]
        all_shown.extend(c["place_id"] for c in r["cards"])
        print(f"지면={r['surface']:<15} | 통과카드={len(r['cards']):>2}장 | 탈락집계={r['tally']} | 상위={titles}")
    print(f"홈 전체 노출 카드={len(all_shown)}장 | 고유 장소={len(set(all_shown))}곳 (지면 간 중복={len(all_shown) - len(set(all_shown))}건)")

    seoul_cands = [(p, "RADIUS") for p in places if p["sido"] == "서울"]
    day_cards, day_tl = rank_surface(places, seoul_cands, ask_day, "HOME_CONTEXT", surface_max=5000)
    night_cards, night_tl = rank_surface(places, seoul_cands, ask_night, "HOME_CONTEXT", surface_max=5000)
    day_unk = sum(1 for c in day_cards if c["hours_state"] == "UNKNOWN")
    night_unk = sum(1 for c in night_cards if c["hours_state"] == "UNKNOWN")
    print("\n=== 야간 규칙(21:00~07:00) 검증 ===")
    print(f"주간(11:00) 통과={len(day_cards):,}곳 (UNKNOWN 포함={day_unk:,}곳) | 탈락={day_tl}")
    print(f"야간(22:00) 통과={len(night_cards):,}곳 (UNKNOWN 포함={night_unk:,}곳) | 탈락={night_tl}")

    # 서울 장소 부분집합(3,236곳) 결정적 CBF 선계산
    seoul_places = [p for p in places if p["sido"] == "서울"]
    t_cbf = time.time()
    nbrs, n_terms = build_cbf_neighbors(seoul_places, k=30)
    cbf_sec = time.time() - t_cbf
    sample_p = seoul_places[0]
    by_id = {p["id"]: p for p in places}
    sim_cands = [(by_id[nid], "CBF") for nid, _s in nbrs[sample_p["id"]]]
    sim_cards, sim_tl = rank_surface(places, sim_cands, ask_day, "DETAIL_SIMILAR", surface_max=10)
    print("\n=== DETAIL_SIMILAR 결정적 CBF 선계산 & 공유 랭커 통과 (서울 3,236곳) ===")
    print(f"바이그램 어휘={n_terms:,}개 | 선계산 시간={cbf_sec:.2f}s | 기준 장소='{sample_p['title']}'")
    print(f"이웃 30곳 중 지금 출발 가능 통과={len(sim_cards)}장 | 탈락={sim_tl}")
    print("상위 3곳:", [f"{c['title']}({c['score']:.3f})" for c in sim_cards[:3]])
    print(f"\n총 실행 시간: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    run()
