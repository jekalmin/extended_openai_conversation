#!/usr/bin/env bash
# Run Home Assistant before and after a change, side by side.
#
#   scripts/pr-env.sh <PR number | git ref>   before -> :8123, after -> :8124
#   scripts/pr-env.sh test                    ruff, mypy and pytest on both sides
#   scripts/pr-env.sh eval                    evals/ with a real model; costs tokens
#   scripts/pr-env.sh ask "<text>"            say it to both agents; replies and tool calls
#   scripts/pr-env.sh api before|after <path> [json]   call that instance's REST API
#   scripts/pr-env.sh down                    remove both and restart the dev instance
#
# "before" is the branch the change targets (develop for a git ref); "after" is
# that branch with the change merged. Both start from a copy of .ha-config, so
# log in with the dev instance's account, and act on the same devices: make test
# devices as helpers in the dev instance and expose them to Assist. "ask" and
# "api" need HA_TOKEN in .env: a long-lived access token of the dev instance.
# "eval" needs OPENAI_API_KEY in .env or the environment, and compares before
# and after when they exist, else runs the current tree. EVAL_RUNS and
# EVAL_MODEL override the runs per scenario and the model.
#
# The change runs with the API key stored in .ha-config: read its diff first.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
work="$root/.pr-env"
image="ghcr.io/home-assistant/home-assistant:${HA_VERSION:-stable}"
compose=(docker compose --project-directory "$root" -f "$root/compose.yaml")

instance() { # before|after port command...
  local name=$1 port=$2
  shift 2
  HA_CONFIG="$work/$name-config" HA_SOURCE="$work/$name" HA_PORT="$port" \
    "${compose[@]}" -p "pr-env-$name" "$@"
}

remove() {
  instance before 8123 down 2>/dev/null || true
  instance after 8124 down 2>/dev/null || true
  # Home Assistant runs as root, so its files need a container to be deleted.
  if [ -d "$work" ]; then
    docker run --rm -v "$work:/work" --entrypoint sh "$image" -c 'rm -rf /work/*-config'
  fi
  for name in before after; do
    git -C "$root" worktree remove --force "$work/$name" 2>/dev/null || true
  done
}

usage() {
  sed -n '2,/^set -euo/{/^set/!p}' "$0" >&2
  exit 2
}

url() { # before|after
  local port=8123
  [ "$1" = before ] || port=8124
  local address
  address="$(instance "$1" "$port" port ha 8123)"
  echo "http://${address/0.0.0.0/127.0.0.1}"
}

api() { # before|after path [json]
  local token
  token="$(sed -n 's/^HA_TOKEN=//p' "$root/.env")"
  [ -n "$token" ] || { echo "Set HA_TOKEN in .env" >&2; exit 1; }
  # The token goes through stdin so that it never shows up in the process list.
  printf 'header = "Authorization: Bearer %s"\n' "$token" |
    curl -fsS -K - -H 'Content-Type: application/json' ${3:+--data "$3"} "$(url "$1")$2"
}

ask() { # text
  local body since name
  body="$(python3 -c 'import json, sys; print(json.dumps({"text": sys.argv[1], "agent_id": "conversation.extended_openai_conversation", "language": "en"}))' "$1")"
  for name in before after; do
    echo "== $name"
    since="$(date +%s)"
    api "$name" /api/conversation/process "$body" |
      python3 -c 'import json, sys; r = json.load(sys.stdin)["response"]; print(r["response_type"], "|", r["speech"]["plain"]["speech"])'
    docker logs --since "$since" "pr-env-$name-ha-1" 2>&1 |
      grep -E 'Response Tool Calls| ERROR ' | sed 's/\x1b\[[0-9;]*m//g' || true
  done
}

evaluate() {
  local name
  if [ -z "${OPENAI_API_KEY:-}" ] && [ -f "$root/.env" ]; then
    OPENAI_API_KEY="$(sed -n 's/^OPENAI_API_KEY=//p' "$root/.env")"
  fi
  export OPENAI_API_KEY
  local run=("${compose[@]}" run --rm -e OPENAI_API_KEY -e EVAL_RUNS -e EVAL_MODEL)
  local pytest=(pytest evals -q -p no:cacheprovider --show-capture=no --tb=line)
  if [ ! -d "$work/before" ]; then
    "${run[@]}" dev "${pytest[@]}"
    return
  fi
  for name in before after; do
    echo "== $name"
    # Both sides are judged by this checkout's scenarios.
    mkdir -p "$work/$name/evals" "$work/$name/tests"
    "${run[@]}" -v "$work/$name:/workspace" -v "$root/evals:/workspace/evals" \
      -v "$root/tests:/workspace/tests" dev "${pytest[@]}" || true
  done
}

run_tests() {
  local base name channel
  base="$(git -C "$work/before" rev-parse HEAD)"
  for channel in stable dev; do
    # DATE refreshes the image daily, as HA dev moves.
    CHANNEL=$channel DATE="$(date +%F)" "${compose[@]}" build -q dev
    for name in before after; do
      echo "== $name, HA $channel"
      CHANNEL=$channel "${compose[@]}" run --rm -v "$work/$name:/workspace" dev \
        pytest tests -q -p no:cacheprovider --timeout=30 --show-capture=no --tb=short 2>&1 |
        grep -E '^(FAILED|ERROR)|[0-9]+ (passed|failed)' || true
    done
  done
  for name in before after; do
    CHANNEL=stable "${compose[@]}" run --rm -v "$work/$name:/workspace" dev \
      sh -c 'exec 2>&1
             ruff check --no-cache custom_components; ruff format --no-cache --check custom_components
             mypy --cache-dir=/dev/null custom_components/extended_openai_conversation' >"$work/$name.lint" || true
    sed -E 's/:[0-9]+:/:/' "$work/$name.lint" | sort >"$work/$name.sorted"
  done
  echo "== lint and type errors new in this change (since $base)"
  comm -13 "$work/before.sorted" "$work/after.sorted"
}

case "${1:-}" in
  test) run_tests; exit ;;
  eval) evaluate; exit ;;
  ask) [ $# -eq 2 ] || usage; ask "$2"; exit ;;
  api) [ $# -ge 3 ] || usage; api "$2" "$3" "${4:-}"; echo; exit ;;
esac
[ $# -eq 1 ] || usage

if [ "$1" = down ]; then
  restart="$([ -f "$work/restart-dev" ] && echo yes || true)"
  remove
  rm -rf "$work"
  [ -z "$restart" ] || "${compose[@]}" start ha
  exit
fi

[ -d "$root/.ha-config/.storage" ] || {
  echo "Set up the dev instance first: docker compose up -d ha, then finish onboarding." >&2
  exit 1
}

if [[ $1 =~ ^[0-9]+$ ]]; then
  base="$(cd "$root" && gh pr view "$1" --json baseRefName -q .baseRefName)"
  git -C "$root" fetch -q origin "$base"
  base="origin/$base"
  git -C "$root" fetch -q origin "pull/$1/head"
  change="$(git -C "$root" rev-parse FETCH_HEAD)"
else
  git -C "$root" fetch -q origin develop
  base=origin/develop
  change="$(git -C "$root" rev-parse --verify "$1^{commit}")"
fi

remove
mkdir -p "$work"
git -C "$root" worktree add -q --detach "$work/before" "$base"
git -C "$root" worktree add -q --detach "$work/after" "$base"
if ! git -C "$work/after" -c user.name=pr-env -c user.email=pr-env@localhost \
  merge -q --no-edit --no-gpg-sign "$change"; then
  echo "The change conflicts with $base:" >&2
  git -C "$work/after" diff --name-only --diff-filter=U >&2
  exit 1
fi

echo "Changed files ($base -> after):"
git -C "$work/after" diff --stat "$base" HEAD

# The dev instance holds port 8123 and is writing to the config we copy.
if [ -n "$("${compose[@]}" ps -q --status running ha)" ]; then
  "${compose[@]}" stop ha
  touch "$work/restart-dev"
fi

for name in before after; do
  mkdir "$work/$name-config"
  docker run --rm -v "$root/.ha-config:/from:ro" -v "$work/$name-config:/to" \
    --entrypoint sh "$image" -c \
    'cp -a /from/. /to/ && rm -rf /to/*.log* /to/.ha_run.lock /to/tts && cat >>/to/configuration.yaml <<YAML

logger:
  logs:
    custom_components.extended_openai_conversation: info
YAML'
done

instance before 8123 up -d ha
instance after 8124 up -d ha

# The web server answers long before Home Assistant has finished starting.
for name in before after; do
  ready=
  for _ in $(seq 90); do
    if grep -qs '^HA_TOKEN=.' "$root/.env"; then
      api "$name" /api/config 2>/dev/null | grep -q '"state":"RUNNING"' && ready=yes
    else
      curl -fs -o /dev/null "$(url "$name")/manifest.json" && ready=yes
    fi
    [ -z "$ready" ] || break
    sleep 2
  done
  [ -n "$ready" ] || {
    echo "Home Assistant ($name) did not finish starting" >&2
    exit 1
  }
done

echo "before ($base): port 8123"
echo "after  (merged):  port 8124"
