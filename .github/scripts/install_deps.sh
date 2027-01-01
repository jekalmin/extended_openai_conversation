#!/usr/bin/env bash
# Install test dependencies at the versions Home Assistant itself declares.
# Usage: install_deps.sh stable|dev
set -euo pipefail

channel="$1"

# The test harness decides which Home Assistant release "stable" is.
pip install -r requirements_test.txt

ha_dir() {
  python -c 'import homeassistant, pathlib; print(pathlib.Path(homeassistant.__file__).parent)'
}

if [ "$channel" = dev ]; then
  # The pinned harness lags behind core's dev branch, so take the newest pre-release.
  pip install --upgrade --pre pytest-homeassistant
  constraints="$(mktemp)"
  curl -fsSL -o "$constraints" https://raw.githubusercontent.com/home-assistant/core/dev/homeassistant/package_constraints.txt
  homeassistant="homeassistant @ git+https://github.com/home-assistant/core.git@dev"
else
  constraints="$(ha_dir)/package_constraints.txt"
  homeassistant="homeassistant==$(python -c 'from importlib.metadata import version; print(version("homeassistant"))')"
fi

# Naming homeassistant here makes pip apply the constraints to its dependencies too.
pip install --upgrade -c "$constraints" "$homeassistant"

# Requirements of the integrations this component builds on.
requirements="$(python - "$(ha_dir)" <<'PY'
import json, pathlib, sys

for name in ("conversation", "openai_conversation", "rest", "scrape"):
    manifest = pathlib.Path(sys.argv[1], "components", name, "manifest.json")
    print(*json.loads(manifest.read_text())["requirements"], sep="\n")
PY
)"
mapfile -t requirements <<< "$requirements"
pip install -c "$constraints" "$homeassistant" "${requirements[@]}"
