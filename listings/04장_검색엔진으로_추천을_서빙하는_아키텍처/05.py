# 실행_환경/memebox_lab/serving.py
class Front:
    def mart_slots(self, mid):
        rows = sorted(self.store.get("recommendation_mart", mid), key=lambda r: r["type"])
        slots = {"basketBase": [], "orderBase": []}
        for row in rows:
            bucket = slots["basketBase" if row["type"].startswith("01") else "orderBase"]
            shown = 0
            for d in row["deals"]:
                if shown > 4:
                    break
                if d in [x["deal"] for x in bucket] or d not in self.on_sale:
                    continue
                bucket.append({"deal": d, "type": row["type"]}); shown += 1
        return slots

    def recommend(self, mid):
        if mid is None:
            return {}
        hit = self.cache.get(mid)
        if hit and hit[0] > time.time():
            return hit[1]
        out = {**self.search_slots(mid), **self.mart_slots(mid)}
        out = {k: v for k, v in out.items() if v}
        if out:
            self.cache[mid] = (time.time() + self.ttl, out)
        return out
