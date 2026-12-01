# 전지면/recsys_mvp/data_lge.py
        bought = [e["item"] for e in evs if e["action"] == "purchase"]
        if member and bought and rng.random() < 0.35:
            t += int(rng.integers(86400, 30 * 86400))
            b = bought[int(rng.integers(len(bought)))]
            evs.append({"item": b, "action": "service", "surface": "ai_chat", "ts": t})
            t += 300
            evs.append({"item": b, "action": "chat", "surface": "ai_chat", "ts": t})
            if rng.random() < 0.4:
                cc = by_cat[str(rng.choice(["care-solutions", "care-accessories"]))]
                it = cc[int(rng.integers(len(cc)))]
                for a in FUNNEL[:int(rng.integers(1, 4))]:
                    t += int(rng.integers(60, 600))
                    evs.append({"item": sku_ids[it["sku"]], "action": a, "surface": "ai_chat", "ts": t})
