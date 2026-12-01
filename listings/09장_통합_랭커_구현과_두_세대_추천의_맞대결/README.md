# 09장_통합_랭커_구현과_두_세대_추천의_맞대결

본문에 실린 순서대로 코드 블록 4개를 그대로 옮겼다.

| 파일 | 절 | 언어 | 첫 줄 |
|---|---|---|---|
| [01.py](01.py) | 9.1.1 후보별 타깃 어텐션과 11차원 후보 피처 | python | `# 전지면/recsys_mvp/models/ranker.py` |
| [02.py](02.py) | 9.2.1 그룹 순위 의사 라벨 증류의 실측과 한계 | python | `# 전지면/recsys_mvp/kd.py` |
| [03.txt](03.txt) | 9.3 FastAPI 서빙과 액션 어휘 복원 버그 | text | `GET /recommend?user_id=900001&k=8  (708 ms)` |
| [04.py](04.py) | 9.3 FastAPI 서빙과 액션 어휘 복원 버그 | python | `# 전지면/recsys_mvp/data.py` |
