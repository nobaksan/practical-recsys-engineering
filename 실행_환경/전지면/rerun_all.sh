#!/bin/bash
# 버그 수정(2026-11-19) 후 12~15장 실측 전부 다시 돌리기. 순서가 중요하다(아티팩트 의존).
set -e
cd "$(dirname "$0")"
PY=../.venv/bin/python
E=../검증_근거
q() { grep -v -iE "warning|on_event|deprecat|lifespan|fastapi.tiangolo|Read more|^\s*$"; }
$PY run_final.py 2>&1 | q > $E/final_eval.log
$PY compare_2015.py 2>&1 | q > $E/15장_2015대2025.log
ARTIFACTS=artifacts_lge.pt NBRS=artifacts_lge_nbrs.json $PY serve_demo.py 2>&1 | q > $E/15장_서빙.txt
$PY scripts/ch12_data_stats.py 2>&1 | q > $E/12장_데이터_통계.txt
$PY scripts/ch12_split_leak.py 2>&1 | q > $E/12장_분할과_누수.txt
$PY scripts/ch12_action_vocab_check.py 2>&1 | q > $E/12장_액션어휘_확인.txt
$PY scripts/ch13_retrievers.py 2>&1 | q > $E/13장_리트리버_분석.txt
$PY scripts/ch13_graph_selfloop.py 2>&1 | q > $E/13장_그래프_자기이웃.txt
$PY scripts/ch14_rerank_baseline.py 2>&1 | q > $E/14장_리랭커_기준선.txt
for s in 8 9; do $PY run_final.py --seed $s 2>&1 | q > $E/final_eval_s$s.log; done
$PY run_final.py --kd 2>&1 | q > $E/final_eval_kd.log
echo ALL_DONE
