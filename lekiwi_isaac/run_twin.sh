#!/usr/bin/env bash
# Isaac Sim twin that copies the real robot. Extra: --headless, --scene file.usd
here="$(dirname "$(readlink -f "$0")")"
source "$here/setup_env.sh"
lekiwi_py "$here/scripts/lekiwi_twin.py" "$@"
