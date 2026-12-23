#!/usr/bin/env bash
# 커밋된 코드(HEAD)를 연구실 GPU 서버에 배포한다. 이 PC의 Git Bash에서 실행한다.
#   bash scripts/deploy.sh               # 테스트 → 전송 → 압축 해제 → (필요하면) 재시작 → 확인
#   bash scripts/deploy.sh --skip-tests  # 테스트 생략
# - 머지된 origin/main과 같은 커밋에서만 배포한다(브랜치·PR 규칙).
# - 커밋되지 않은 변경은 배포되지 않는다(git archive HEAD).
# - server/, wit/, pyproject.toml, uv.lock이 지난 배포 이후 바뀌었을 때만 분석 서버를 재시작한다.
#   uv.lock이 바뀌면 서버에서 uv sync도 한다. web/만 바뀌면 재시작하지 않는다.
# - 배포한 커밋은 서버의 ~/work/was-it-there/.deployed에 남긴다.
# - 사진·가중치는 저장소에 없으므로 전송되지 않는다. 서버의 web/demo 등 기존 파일은 지우지 않는다.
set -euo pipefail

HOST="${WIT_HOST:-gpu24}"
cd "$(git rev-parse --show-toplevel)"

if [[ " $* " != *" --skip-tests "* ]]; then
  echo "== 테스트"
  HF_HUB_OFFLINE=1 uv run --frozen python -m pytest -q
  node --test tests/*.test.js > /dev/null
fi

if [ -n "$(git status --porcelain -- server web wit pyproject.toml uv.lock)" ]; then
  echo "주의: server/web/wit에 커밋되지 않은 변경이 있다. 커밋된 HEAD만 배포한다."
fi

# 머지된 main만 배포한다. 다른 커밋을 꼭 배포해야 하면 --force-head(시험용, 사용자 승인 필요).
git fetch -q origin main
if [ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ] && [[ " $* " != *" --force-head "* ]]; then
  echo "중단: HEAD가 origin/main과 다르다. main으로 전환해 최신으로 맞춘 뒤 배포한다(git switch main && git pull)."
  exit 1
fi

HEAD_SHA=$(git rev-parse HEAD)
DEPLOYED=$(ssh "$HOST" 'cat ~/work/was-it-there/.deployed 2>/dev/null' || true)
RESTART=1; SYNC=0
if [ -n "$DEPLOYED" ] && git cat-file -e "$DEPLOYED^{commit}" 2>/dev/null; then
  CHANGED=$(git diff --name-only "$DEPLOYED" HEAD -- server wit pyproject.toml uv.lock)
  [ -z "$CHANGED" ] && RESTART=0
  git diff --quiet "$DEPLOYED" HEAD -- uv.lock pyproject.toml || SYNC=1
else
  echo "지난 배포 기록이 없어 분석 서버를 재시작한다."
fi

echo "== 전송 ${HEAD_SHA:0:7} (지난 배포 ${DEPLOYED:0:7})"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
git archive --format=tar.gz -o "$TMP/deploy.tgz" HEAD server web wit pyproject.toml uv.lock
scp -q "$TMP/deploy.tgz" "$HOST:work/deploy.tgz"

ssh "$HOST" SHA="$HEAD_SHA" RESTART="$RESTART" SYNC="$SYNC" bash -s <<'REMOTE'
set -euo pipefail
source "$HOME/work/wit-env.sh"
cd "$HOME/work/was-it-there"
tar -xzf "$HOME/work/deploy.tgz" && rm "$HOME/work/deploy.tgz"
if [ "$SYNC" = 1 ]; then
  echo "== uv sync"; uv sync --frozen --python 3.14 --no-dev
fi
if [ "$RESTART" = 1 ]; then
  for pid in $(pgrep -f "uvicorn server.main:app" || true); do kill "$pid"; done
  sleep 2
  echo "== 분석 서버 재시작"
else
  echo "== 웹 파일만 바뀌어 재시작하지 않음"
fi
echo "$SHA" > .deployed
REMOTE

# 꺼진 프로세스를 띄우고 상태를 확인한다(재시작한 분석 서버 포함).
bash scripts/server-up.sh
