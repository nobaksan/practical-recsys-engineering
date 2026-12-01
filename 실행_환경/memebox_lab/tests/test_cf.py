"""Mahout 정의와 손으로 계산한 값이 같은지 확인한다."""
import math

import numpy as np

from memebox_lab.cf import DataModel, item_based, user_based, SIMS


def dm():
    # u1: a=5 b=3 c=4 / u2: a=4 b=1 c=5 d=2 / u3: a=1 d=5 / u4: a=1 b=1 c=1 (상수 선호)
    t = [(1, "a", 5), (1, "b", 3), (1, "c", 4),
         (2, "a", 4), (2, "b", 1), (2, "c", 5), (2, "d", 2),
         (3, "a", 1), (3, "d", 5),
         (4, "a", 1), (4, "b", 1), (4, "c", 1)]
    return DataModel(t)


def sim(name, m, u, v):
    i, j = m.uidx[u], m.uidx[v]
    f = SIMS[name]
    args = (m.R[[i]], m.B[[i]], m.R[[j]], m.B[[j]])
    return f(*args, m.R.shape[1])[0, 0] if name == "llr" else f(*args)[0, 0]


def test_pearson_on_co_rated_items_only():
    m = dm()
    # u1, u2 는 a,b,c 를 함께 가졌다: x=(5,3,4) y=(4,1,5)
    x, y = np.array([5, 3, 4.]), np.array([4, 1, 5.])
    want = np.corrcoef(x, y)[0, 1]
    assert math.isclose(sim("pearson", m, 1, 2), want, rel_tol=1e-9)
    # 겹치는 아이템이 a 하나뿐이면 분산 0 → NaN
    assert math.isnan(sim("pearson", m, 1, 3))
    # 상수 선호 유저(u4)와는 언제나 NaN
    assert math.isnan(sim("pearson", m, 1, 4))


def test_uncentered_cosine_is_one_on_single_overlap():
    m = dm()
    assert math.isclose(sim("cosine", m, 1, 3), 1.0)          # 함께 가진 게 a 하나 → 무조건 1
    x, y = np.array([5, 3, 4.]), np.array([4, 1, 5.])
    assert math.isclose(sim("cosine", m, 1, 2), x @ y / np.linalg.norm(x) / np.linalg.norm(y))


def test_tanimoto_ignores_values():
    m = dm()
    assert math.isclose(sim("tanimoto", m, 1, 2), 3 / 4)
    assert math.isclose(sim("tanimoto", m, 1, 4), 1.0)


def test_user_based_needs_two_neighbors():
    m = dm()
    recs, st = user_based(m, "tanimoto", threshold=0.2)
    # u1 의 후보 d 는 이웃 u2, u3 두 명이 가졌다 → 추정 가능
    assert [i for i, _ in recs[1]] == ["d"]
    t12, t13 = 3 / 4, 1 / 4
    assert math.isclose(recs[1][0][1], (t12 * 2 + t13 * 5) / (t12 + t13), rel_tol=1e-6)


def test_item_based_binary_prefs_all_tie():
    t = [(u, i, 1) for u, its in {1: "ab", 2: "abc", 3: "bcd", 4: "ad", 5: "cd"}.items() for i in its]
    m = DataModel(t)
    recs, _ = item_based(m, "cosine")
    # 선호가 전부 1이면 가중 평균 추정치도 전부 1 — 순위가 정보를 잃는다
    assert all(math.isclose(s, 1.0) for r in recs.values() for _, s in r)
