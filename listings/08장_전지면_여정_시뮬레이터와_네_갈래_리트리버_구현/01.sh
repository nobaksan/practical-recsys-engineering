cd 실행_환경/전지면
../.venv/bin/python -m pytest -q tests
../.venv/bin/python run_final.py             # 본 실험(시드 7, 약 340초)
../.venv/bin/python run_final.py --seed 8    # 시드 변경 반복 검증
