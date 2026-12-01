# 실행_환경/memebox_lab/serving.py
class IndexStore:
    def __init__(self, max_index_count=2):
        self.indices, self.aliases = {}, {}
        self.lock = threading.Lock()
        self.max_index_count = max_index_count

    def bulk_index(self, service, path, key, delay=0.0):
        name = f"{service}-{time.strftime('%Y%m%d%H%M%S')}-{len(self.indices)}"
        docs = {}
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                docs.setdefault(d[key], []).append(d)
                time.sleep(delay)
        self.indices[name] = docs
        return name

    def swap_alias(self, alias, new):
        with self.lock:
            old = self.aliases.get(alias)
            self.aliases[alias] = new
        keep = sorted([n for n in self.indices if n.startswith(alias + "-")], reverse=True)
        for n in keep[self.max_index_count:]:
            if n != new:
                del self.indices[n]
        return old

    def swap_alias_original(self, alias, new):
        with self.lock:
            self.aliases[alias] = new
            if self.aliases.get(alias, "").startswith(alias + "-"):
                del self.aliases[alias]
