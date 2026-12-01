# 전지면/recsys_mvp/voyanote_rec.py
def assess_place(place: dict, ask: dict, via: str):
    if place["category"] == "야영 캠핑":
        return None, "ineligible"
    if place.get("report_count", 0) >= 3 or place.get("status") in ("ENDED", "CANCELED"):
        return None, "trust"
    preset = ask.get("preset")
    dist_km = estimate_dist_km(ask["sido"], ask["sigungu"], place)
    if preset == "WITH_KIDS":
        if place["kind"] not in ("관광지", "문화시설", "레포츠", "음식점") or MEMORIAL_RX.search(place["title"]):
            return None, "preset"
    trv_min = travel_minutes(dist_km, driving=(preset == "DRIVING"))
    h_state, wait_min, hour = place["hours_state"], place.get("wait_min", 0), ask.get("hour", 11)
    if h_state in ("CLOSED_TODAY", "CLOSED_FOR_DAY") or wait_min > MAX_WAIT_MIN:
        return None, "closed_today"
    if is_night_hour(hour) and h_state == "UNKNOWN":
        return None, "closed_today"
    if 2 * trv_min + wait_min + STAY_MIN > BUDGET_MINUTES.get(ask.get("budget", "H4"), 240):
        return None, "over_budget"
    if (bool(ask.get("rainy", False)) or preset == "RAINY_DAY") and place["setting"] != "INDOOR":
        return None, "weather"
    comps = {
        "access": math.exp(-trv_min / 40.0),
        "open": OPEN_SCORES.get(h_state, 0.45),
        "weather": 0.9 if place["setting"] == "INDOOR" else (0.5 if ask.get("rainy") else 1.0),
        "fresh": 0.5 ** (max(place["days_since_mod"], 0) / 30.0),
        "quiet": 0.5,
        "quality": (0.4 if place["has_image"] else 0.0) + (0.2 if len(place.get("overview", "")) >= 200 else 0.0),
        "benefit": (0.3 if place["free"] else 0.0) + (0.3 if place["has_value_shop"] else 0.0),
    }
    w = preset_weights(preset)
    score = round(sum(w[k] * comps[k] for k in w), 6)
    return {"place_id": place["id"], "title": place["title"], "kind": place["kind"],
            "region": place["region"], "hours_state": h_state, "score": score, "via": via}, None
