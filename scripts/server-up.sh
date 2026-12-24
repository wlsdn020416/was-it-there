#!/usr/bin/env bash
# 연구실 GPU 서버에서 꺼진 프로세스만 다시 띄운다(이미 도는 것은 건드리지 않는다).
#   분석 서버(uvicorn, 127.0.0.1:8000), 웹 정적 서버(127.0.0.1:8765), 개인 Tailscale(Funnel)
# 서버 컨테이너가 재시작되면 세 프로세스가 모두 꺼진다. 그때 이 PC(Git Bash)에서 실행한다.
#   bash scripts/server-up.sh            # 상태 확인 후 꺼진 것만 실행
#   bash scripts/server-up.sh --status   # 확인만
# 접속 별칭은 WIT_HOST(기본 gpu24), 서버 코드 위치는 ~/work/was-it-there.
set -euo pipefail

HOST="${WIT_HOST:-gpu24}"
MODE="${1:-up}"

ssh "$HOST" MODE="$MODE" bash -s <<'REMOTE'
set -uo pipefail
source "$HOME/work/wit-env.sh"
APP="$HOME/work/was-it-there"
TS="$HOME/work/bin/tailscale --socket=$HOME/work/tailscale/tailscaled.sock"

running() { pgrep -f "$1" >/dev/null; }

start() { # 이름, 패턴, 로그, 명령...
  local name="$1" pattern="$2" log="$3"; shift 3
  if running "$pattern"; then
    echo "  $name: 실행 중"
  elif [ "$MODE" = "--status" ]; then
    echo "  $name: 꺼짐"
  else
    # 출력 연결을 괄호 전체에 걸고 exec로 바꿔야 중간 bash가 SSH 출력을 잡고 남지 않는다.
    (cd "$APP" && exec setsid nohup "$@") > "$log" 2>&1 < /dev/null &
    echo "  $name: 시작함"
  fi
}

echo "[$(hostname)] 프로세스"
start tailscaled "work/bin/tailscaled" "$HOME/work/tailscaled.log" \
  "$HOME/work/bin/tailscaled" --tun=userspace-networking \
  --statedir="$HOME/work/tailscale" --socket="$HOME/work/tailscale/tailscaled.sock"
start "분석 서버" "uvicorn server.main:app" "$HOME/work/server.log" \
  env CUDA_MEMORY_FRACTION=0.1 .venv/bin/uvicorn server.main:app --workers 1 --host 127.0.0.1 --port 8000
start "웹 서버" "http.server 8765" "$HOME/work/web.log" \
  python3 -m http.server 8765 --bind 127.0.0.1 --directory web

echo "분석 서버 확인(모델 적재에 30초 안팎 걸린다)"
for _ in $(seq 1 30); do
  if out=$(curl -sf 127.0.0.1:8000/api/v1/health); then echo "  $out"; break; fi
  sleep 3
done
[ -n "${out:-}" ] || echo "  응답 없음: ~/work/server.log를 확인"

echo "웹 서버: $(curl -s -o /dev/null -w '%{http_code}' 127.0.0.1:8765/)"
echo "Funnel 경로: $($TS funnel status 2>/dev/null | grep -c proxy)개 (정상 2개: /, /api)"
REMOTE
