#!/bin/bash
# S7: configurations of figure 1
set -e; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
into S7
$PY $CODE/snapshots.py 40 20000 -3.9,-3.4,-3.2,0.0,0.6,0.83,1.2
