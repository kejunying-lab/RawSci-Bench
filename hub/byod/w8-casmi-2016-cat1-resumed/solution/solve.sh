#!/bin/sh
set -eu
mkdir -p /logs/artifacts
printf %s "$RAWSCI_REFERENCE" | base64 -d > /logs/artifacts/answers.jsonl
test -s /logs/artifacts/answers.jsonl
