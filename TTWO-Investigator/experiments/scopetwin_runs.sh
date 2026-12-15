#!/bin/zsh
# ScopeTwin-NLI arms (run from repo root). Usage: experiments/scopetwin_runs.sh "1 2 3" "full plain notags nonatural"
set -e
PY=.venv/bin/python
for s in ${=1}; do for arm in ${=2}; do
  case $arm in
    full)      $PY -m ttwo.train.scopetwin_train --tag full_s$s --seed $s ;;
    plain)     $PY -m ttwo.train.scopetwin_train --tag plain_s$s --seed $s --no-tags --no-canon --alpha 0 --beta 0 --smooth 0 ;;
    notags)    $PY -m ttwo.train.scopetwin_train --tag notags_s$s --seed $s --no-tags ;;
    nonatural) $PY -m ttwo.train.scopetwin_train --tag nonatural_s$s --seed $s --no-natural ;;
  esac
done; done
echo ALL_DONE
