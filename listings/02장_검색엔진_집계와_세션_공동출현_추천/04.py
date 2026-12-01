# 실행_환경/memebox_lab/gen_logs.py
YOUNG = ["틴트", "쿠션", "아이섀도", "립밤", "선크림", "시트마스크", "블러셔", "토너패드", "마스카라"]
MIDDLE = ["세럼", "수분크림", "선크림", "쿠션", "토너", "폼클렌저", "앰플", "파운데이션", "샴푸"]
SENIOR = ["아이크림", "앰플", "수분크림", "세럼", "파운데이션", "토너", "트리트먼트", "핸드크림"]
MALE = ["올인원", "폼클렌저", "선크림", "샴푸", "선스틱", "향수", "바디워시"]

def user_prefs(rng, gender, age, cat3s):
    names = [c[1] for c in cat3s]
    w = np.full(len(names), 0.2)
    base = MALE if gender == "M" else (YOUNG if age <= 3 else MIDDLE if age <= 6 else SENIOR)
    for n in base:
        w[names.index(n)] += 3.0
    w = w * rng.gamma(1.0, 1.0, len(w))
    k = int(rng.integers(2, 5))
    fav = rng.choice(len(names), size=k, replace=False, p=w / w.sum())
    return [int(f) for f in fav]
