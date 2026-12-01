#!/usr/bin/env bash
# One-time setup: fetch the base simulator (tissue_retract, which contains SurRoL), add this project's
# tissue-retraction tasks to it, and install everything into the current Python environment.
#   bash setup.sh                     # clone into third_party/tissue_retract, then pip install
#   BASE_DIR=/path/to/tissue_retract bash setup.sh   # use an existing checkout instead
#   SKIP_INSTALL=1 bash setup.sh      # only copy the task files (packages already installed)
set -euo pipefail
REPO="$(cd "$(dirname "$0")" && pwd)"
BASE="${BASE_DIR:-$REPO/third_party/tissue_retract}"
BASE_URL="https://github.com/Amritpal-001/tissue_retract.git"
BASE_COMMIT="65c3332c5ca3086449af57ac7c52fa83578f90f0"   # version the results were produced with

if [ ! -d "$BASE/SurRoL" ]; then
  git clone "$BASE_URL" "$BASE"
  git -C "$BASE" checkout -q "$BASE_COMMIT"
fi

TASKS="$BASE/SurRoL/surrol/tasks"; INIT="$BASE/SurRoL/surrol/gym/__init__.py"
cp "$REPO"/surrol_ext/tissue_retract_cmdp.py "$REPO"/surrol_ext/tissue_retract_cmdp_v2.py \
   "$REPO"/surrol_ext/tissue_retract_v6.py "$REPO"/surrol_ext/tissue_strain.py "$TASKS"/
grep -q "TissueRetractCMDP-v6" "$INIT" || cat "$REPO/surrol_ext/register_envs.txt" >> "$INIT"

if [ "${SKIP_INSTALL:-0}" != 1 ]; then
  pip install -e "$BASE/SurRoL"
  pip install -r "$REPO/requirements.txt"
fi
python -c "import gym, surrol.gym; e = gym.make('TissueRetractCMDP-v6'); e.reset(); print('TissueRetractCMDP-v6 OK')"
