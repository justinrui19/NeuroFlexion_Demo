#!/bin/bash
# Double-click to start NeuroFlexion. The first run installs what it needs.
#   ./start.command               live: headset → decoder → glove
#   ./start.command replay        play the included recording, no hardware needed
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  for p in python3.13 python3.12 python3.11 python3; do command -v "$p" >/dev/null && PY="$p" && break; done
  [ -n "$PY" ] || { echo "Install Python 3.11 or newer from python.org, then try again."; exit 1; }
  echo "First run: installing (about a minute)…"
  "$PY" -m venv .venv
fi
if [ requirements.txt -nt .venv/.installed ]; then
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -r requirements.txt
  touch .venv/.installed
fi
exec .venv/bin/python -m neuroflexion "${@:-run}"
