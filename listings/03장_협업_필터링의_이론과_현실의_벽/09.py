# 실행_환경/memebox_lab/evaluate.py
order = ["최근 본 딜의 연관 딜", "보정: 장바구니 아이템CF(LLR·유사도 합)", "관심 카테고리 인기", "인기(전체)"]
merged = {}
for u in users:
    lists = [[i for i, _ in kept[o].get(u, [])] for o in order]
    out, have = [], set()
    for j in range(K):
        for lst in lists:
            if j < len(lst) and lst[j] not in have and len(out) < K:
                have.add(lst[j]); out.append((lst[j], 0))
    merged[u] = out
