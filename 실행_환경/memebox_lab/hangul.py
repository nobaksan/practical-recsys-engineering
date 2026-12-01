"""11장 — 초성·자모·한영 키 변환.

한글 음절은 유니코드에서 계산으로 분해된다.
    코드 = 0xAC00 + (초성 × 21 + 중성) × 28 + 종성      (초성 19 · 중성 21 · 종성 28)
자동완성 색인에 키워드마다 세 필드를 더 붙여 두면 다음 입력이 모두 '틴트' 로 이어진다.
    초성     ㅌㅌ          → chosung  "ㅌㅌ"
    자모     틴ㅌ, 티      → jamo     "ㅌㅣㄴㅌㅡ"
    한영 키  xlsxm         → english  "xlsxm"   (한글 자판 상태를 잊고 친 영문)
"""
CHO = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
JUNG = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
JONG = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
# 겹모음·겹받침은 두 번 누른다
SPLIT = {"ㅘ": "ㅗㅏ", "ㅙ": "ㅗㅐ", "ㅚ": "ㅗㅣ", "ㅝ": "ㅜㅓ", "ㅞ": "ㅜㅔ", "ㅟ": "ㅜㅣ", "ㅢ": "ㅡㅣ",
         "ㄳ": "ㄱㅅ", "ㄵ": "ㄴㅈ", "ㄶ": "ㄴㅎ", "ㄺ": "ㄹㄱ", "ㄻ": "ㄹㅁ", "ㄼ": "ㄹㅂ", "ㄽ": "ㄹㅅ",
         "ㄾ": "ㄹㅌ", "ㄿ": "ㄹㅍ", "ㅀ": "ㄹㅎ", "ㅄ": "ㅂㅅ"}
# 두벌식 자판: 자모 → 영문 키
KEY = dict(zip("ㅂㅈㄷㄱㅅㅛㅕㅑㅐㅔㅁㄴㅇㄹㅎㅗㅓㅏㅣㅋㅌㅊㅍㅠㅜㅡ", "qwertyuiopasdfghjklzxcvbnm"))
KEY.update({"ㅃ": "Q", "ㅉ": "W", "ㄸ": "E", "ㄲ": "R", "ㅆ": "T", "ㅒ": "O", "ㅖ": "P"})


def decompose(ch):
    """음절 → (초성, 중성, 종성). 음절이 아니면 None."""
    code = ord(ch) - 0xAC00
    if not 0 <= code < 11172:
        return None
    return CHO[code // 588], JUNG[(code % 588) // 28], JONG[code % 28]


def chosung(text):
    return "".join(d[0] if (d := decompose(c)) else c for c in text)


def jamo(text):
    """자모 열. 겹모음·겹받침도 낱자로 편다 — '틴ㅌ' 같은 입력 중간 상태와 맞추기 위해."""
    out = []
    for c in text:
        d = decompose(c)
        parts = "".join(d) if d else c
        out.append("".join(SPLIT.get(p, p) for p in parts))
    return "".join(out)


def eng_keys(text):
    """한글을 두벌식으로 칠 때 누르는 영문 키 열."""
    return "".join(KEY.get(j, j) for j in jamo(text))


def is_chosung_only(q):
    return bool(q) and all(c in CHO or c == " " for c in q)


def match(q, keyword):
    """입력 q 가 keyword 로 이어질 수 있는가 — 원문·초성·자모·한영 키 접두 일치."""
    q = q.strip()
    if not q:
        return False
    if keyword.startswith(q):
        return True
    if is_chosung_only(q):
        return chosung(keyword).startswith(q)
    if q.isascii():
        return eng_keys(keyword).startswith(q.lower()) or eng_keys(keyword).startswith(q)
    return jamo(keyword).startswith(jamo(q))


if __name__ == "__main__":
    for w in ("틴트", "수분크림", "남자올인원", "괜찮은"):
        print(w, decompose(w[0]), chosung(w), jamo(w), eng_keys(w))
    for q in ("ㅌㅌ", "틴ㅌ", "티", "xlsx", "tnqns", "ㅅㅂㅋ"):
        print(f"{q!r:8} →", [k for k in ("틴트", "립틴트", "수분크림", "선크림") if match(q, k)])
