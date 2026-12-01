# deploy/collect-cron.sh (보야노트 일일 04:30 자동 배치 핵심 흐름)
set -euo pipefail
cargo run --release -p collect -- sync --regions 11,41,28
cargo run --release -p collect -- enrich          # 일일 장부 950콜 한도 내 우선순위 상세 보강
cargo run --release -p collect -- reparse         # 원문 JSONB 기반 멱등 운영시간 재해석
cargo run --release -p collect -- neighbors       # BTreeMap 비트 결정적 CBF 이웃 30곳 선계산
cargo run --release -p search -- search-index     # text_hash 증분 임베딩 및 places 별칭 전환
cargo run --release -p server --bin recommend-audit -- --surfaces all --preset all --weather clear
