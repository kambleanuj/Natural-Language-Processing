#!/bin/zsh
# PeriodTwin with LLM-written training questions (periodtwin_llmq). Run from repo root.
# 1) re-score frozen baselines and the old template-only models on the LLM held-out set
# 2) train 3 arms x 3 seeds on template + LLM questions (--data both)
set -e
PY=.venv/bin/python
$PY -m ttwo.train.periodtwin_train --tag frozen_llmeval --eval-only --no-prefix
$PY -m ttwo.train.periodtwin_train --tag frozenprefix_llmeval --eval-only --prefix
for arm in twin bm25 none; do for s in 1 2 3; do
  $PY -m ttwo.train.periodtwin_train --tag ${arm}_s${s}_llmeval --eval-only --eval-model models/periodtwin_${arm}_s${s}
done; done
for s in 1 2 3; do for arm in twin bm25 none; do
  $PY -m ttwo.train.periodtwin_train --tag ${arm}llm_s${s} --negatives $arm --data both --seed $s
done; done
echo ALL_DONE
