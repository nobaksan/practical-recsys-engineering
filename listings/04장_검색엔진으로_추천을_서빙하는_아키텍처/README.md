# 04장_검색엔진으로_추천을_서빙하는_아키텍처

본문에 실린 순서대로 코드 블록 9개를 그대로 옮겼다.

| 파일 | 절 | 언어 | 첫 줄 |
|---|---|---|---|
| [01.sql](01.sql) | 4.2.1 여덟 개 마트를 한 스키마로 묶는 5자리 타입 코드 | sql | `-- recommendation-mart/sql.list.sql (핵심 발췌)` |
| [02.json](02.json) | 4.3 블루-그린 색인과 원자적 별칭 교체의 함정 | json | `{` |
| [03.py](03.py) | 4.4 유니코드 한글 음절 산술 분해와 세 갈래 자동완성 | python | `# 실행_환경/memebox_lab/hangul.py` |
| [04.py](04.py) | 4.5.1 마트 덤프부터 별칭 저장소와 슬롯 조립까지 연결하기 | python | `# 실행_환경/memebox_lab/serving.py` |
| [05.py](05.py) | 4.5.1 마트 덤프부터 별칭 저장소와 슬롯 조립까지 연결하기 | python | `# 실행_환경/memebox_lab/serving.py` |
| [06.py](06.py) | 4.5.1 마트 덤프부터 별칭 저장소와 슬롯 조립까지 연결하기 | python | `# 실행_환경/memebox_lab/serving.py` |
| [07.sh](07.sh) | 4.5.2 배치 기동 실측과 회원 500003 응답이 드러낸 창 불일치 중복 | bash | `.venv/bin/python -m memebox_lab.serving` |
| [08.txt](08.txt) | 4.5.2 배치 기동 실측과 회원 500003 응답이 드러낸 창 불일치 중복 | text | `{` |
| [09.txt](09.txt) | 4.5.2 배치 기동 실측과 회원 500003 응답이 드러낸 창 불일치 중복 | text | `$ curl "localhost:8898/memebox/recom?mid=500003"` |
