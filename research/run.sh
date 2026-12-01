#!/usr/bin/env bash
# 실험 공간에서 실행할 명령 (research 브랜치에 push 하면 GitHub Actions가 실행)
set -o pipefail
mkdir -p research/out research/cache
ROUND=2 python research/experiment.py 2>&1 | grep -v -i "warning" | tee research/out/experiment_log_round2.txt
