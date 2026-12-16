#!/usr/bin/env bash
# Usage: bash start_game.sh /path/to/wisig [seed]
cd "$(dirname "$0")"
python3 server.py --base "${1:-../wisig}" --seed "${2:-0}"
