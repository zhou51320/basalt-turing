#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${BASALT_TP2_BIN:-}" ]]; then
    ENGINE="$BASALT_TP2_BIN"
elif command -v basalt-tp2 >/dev/null 2>&1; then
    ENGINE="$(command -v basalt-tp2)"
elif [[ -x "$ROOT/bin/basalt-tp2" ]]; then
    ENGINE="$ROOT/bin/basalt-tp2"
else
    echo 'basalt-tp2 was not found. Put it on PATH or set BASALT_TP2_BIN.' >&2
    exit 127
fi

ARGS=(
    --serve
    --native "$ROOT/split-native-q4xl-bf16ple.gguf"
    --mtp "$ROOT/mtp-bf16/rt-lr288-v2"
    --draft-vocab "$ROOT/mtp-bf16/rt-lr288-v2/draft_vocab.bin"
    --max-context "${MAX_CONTEXT:-1048576}"
    --spec "${SPEC:-3}"
    --lookup "${LOOKUP:-15}"
    --conversation-cache-mib "${CONVERSATION_CACHE_MIB:-4096}"
    --batch "${BATCH:-1}"
)

if [[ "${ENABLE_VISION:-0}" == 1 ]]; then
    ARGS+=(--vision)
fi

exec "$ENGINE" "${ARGS[@]}"
