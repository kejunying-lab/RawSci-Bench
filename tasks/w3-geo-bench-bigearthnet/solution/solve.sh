#!/bin/sh
set -eu
mkdir -p /logs/artifacts
cp "$(dirname "$0")/answers.jsonl" /logs/artifacts/answers.jsonl
