#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" != version ]]; then
    exit 2
fi
printf 'version: %s commit=abcdef0\n' "${TEST_VERSION:?provide the test version}"
