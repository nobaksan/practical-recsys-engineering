# 전지면/recsys_mvp/voyanote_rec.py
def pick_top3_mmr(cards, lam: float = 0.8):
    ordered = sorted(cards, key=lambda c: (-c["score"], c["place_id"]))
    picked, used_kinds, used_regions, pool = [], set(), set(), list(ordered)
    while len(picked) < 3 and pool:
        best_idx, best_val = None, -1e9
        for i, c in enumerate(pool):
            if c["kind"] in used_kinds:
                continue
            val = lam * c["score"] - (1.0 - lam) * 0.15 * (1.0 if c["region"] in used_regions else 0.0)
            if val > best_val:
                best_val, best_idx = val, i
        if best_idx is None:
            break
        chosen = pool.pop(best_idx)
        picked.append(chosen)
        used_kinds.add(chosen["kind"])
        used_regions.add(chosen["region"])
    return picked

def assemble_home_surfaces(places, ask: dict, recent_ids, saved_ids):
    by_id = {p["id"]: p for p in places}
    top3, tally_top3 = rank_surface(places, [(p, "RADIUS") for p in places if p["sido"] == ask["sido"]], ask, "HOME_TOP3")
    shown, rails = {c["place_id"] for c in top3}, [{"surface": "HOME_TOP3", "cards": top3, "tally": tally_top3}]
    for surf, ids, via in [("HOME_RECENT", recent_ids[:20], "DEVICE_RECENT"),
                           ("HOME_SAVED_NOW", saved_ids[:100], "DEVICE_SAVED")]:
        cards, tl = rank_surface(places, [(by_id[i], via) for i in ids if i in by_id and i not in shown], ask, surf)
        if cards:
            shown.update(c["place_id"] for c in cards)
            rails.append({"surface": surf, "cards": cards, "tally": tl})
    rainy_ask = {**ask, "preset": "RAINY_DAY", "rainy": True}
    ctx_cands = [(p, "CONTEXT_PRESET") for p in places if p["sido"] == ask["sido"] and p["id"] not in shown]
    ctx_cards, ctx_tl = rank_surface(places, ctx_cands, rainy_ask, "HOME_CONTEXT")
    if len(ctx_cards) >= 3:
        rails.append({"surface": "HOME_CONTEXT", "cards": ctx_cards, "tally": ctx_tl})
    return rails
