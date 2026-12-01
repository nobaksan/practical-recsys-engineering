"""별칭 교체: 새 인덱스를 채우는 동안에도 조회는 옛 인덱스를 본다."""
import json
import threading

from memebox_lab import hangul
from memebox_lab.serving import IndexStore


def _ndjson(tmp_path, name, rows):
    p = tmp_path / f"{name}.ndjson"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return str(p)


def test_reads_hit_old_index_while_rebuilding(tmp_path):
    st = IndexStore()
    v1 = _ndjson(tmp_path, "v1", [{"mid": 1, "deals": [10], "type": "01001"}])
    v2 = _ndjson(tmp_path, "v2", [{"mid": 1, "deals": [20], "type": "01001"}] * 50)
    st.swap_alias("recommendation_mart", st.bulk_index("recommendation_mart", v1, "mid"))
    seen = []
    t = threading.Thread(target=lambda: seen.append(st.bulk_index("recommendation_mart", v2, "mid", delay=0.002)))
    t.start()
    while t.is_alive():                                   # 색인 중 조회 — 언제나 v1
        assert st.get("recommendation_mart", 1)[0]["deals"] == [10]
    st.swap_alias("recommendation_mart", seen[0])
    assert st.get("recommendation_mart", 1)[0]["deals"] == [20]


def test_original_add_then_wildcard_remove_drops_alias(tmp_path):
    st = IndexStore()
    v1 = _ndjson(tmp_path, "v1", [{"mid": 1, "deals": [10], "type": "01001"}])
    st.swap_alias_original("recommendation_mart", st.bulk_index("recommendation_mart", v1, "mid"))
    assert st.get("recommendation_mart", 1) == []          # 별칭이 사라져 빈 결과


def test_autocomplete_fields():
    assert hangul.chosung("수분크림") == "ㅅㅂㅋㄹ"
    assert hangul.eng_keys("틴트") == "xlsxm"
    assert hangul.eng_keys("꽃") == "Rhc"                   # 쌍자음은 Shift — 대소문자를 지킨다
