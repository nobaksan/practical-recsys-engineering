# 전지면/recsys_mvp/data.py
class InteractionStore:
    def __init__(self, users):
        self.batch = {u["uid"]: list(u["events"])[:-1] for u in users}
        self.live = {u["uid"]: list(u["events"])[-1:] for u in users}

    def history(self, uid: int, limit: int = 64):
        seen, out = set(), []
        merged = sorted(self.batch.get(uid, []) + self.live.get(uid, []), key=lambda e: e["ts"], reverse=True)
        for e in merged:
            key = (e["item"], e["action"])
            if key not in seen:
                seen.add(key)
                out.append(e)
        return list(reversed(out))[-limit:]
