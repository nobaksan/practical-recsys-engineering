import json, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, '/Users/nobaksan/workspace/recsys')
from recsys_mvp.data_lge import parse_catalog

raw = parse_catalog('/Users/nobaksan/workspace/recsys/data/lge_sitemap_product-detail-list.xml')
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
OG_T = re.compile(r'og:title" content="([^"]*)"')
OG_D = re.compile(r'og:description" content="([^"]*)"')

try:
    out = json.load(open('/tmp/lge_texts.json'))
except Exception:
    out = {}

def fetch(it):
    url = f"https://www.lge.co.kr/product/{it['cat']}/{it['sku']}"
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=15)
        h = r.read().decode('utf-8', 'ignore')
        t, d = OG_T.search(h), OG_D.search(h)
        if t:
            name = t.group(1).split('|')[0].strip()
            return it['sku'], {"name": name, "desc": (d.group(1) if d else '')[:300]}
    except Exception:
        pass
    return it['sku'], None

todo = [it for it in raw if it['sku'] not in out]
print(f'total {len(raw)} todo {len(todo)}')
ok = fail = 0
with ThreadPoolExecutor(10) as ex:
    for i, (sku, res) in enumerate(ex.map(fetch, todo)):
        if res:
            out[sku] = res; ok += 1
        else:
            fail += 1
        if (i + 1) % 300 == 0:
            json.dump(out, open('/tmp/lge_texts.json', 'w'))
            print(f'{i+1}/{len(todo)} ok={ok} fail={fail}', flush=True)
json.dump(out, open('/tmp/lge_texts.json', 'w'))
print(f'DONE ok={ok} fail={fail} total={len(out)}')
