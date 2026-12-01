#!/usr/bin/env bash
# 실험 공간에서 실행할 명령 (research 브랜치에 push 하면 GitHub Actions가 실행)
set -o pipefail
mkdir -p research/out
python research/probe.py 2>&1 | tee research/out/probe_log.txt
