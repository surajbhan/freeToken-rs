#!/bin/sh
# Resolve the model, then exec ft-serve (configured via FT_* env vars).
#   FT_MODEL=/models/file.gguf                 use a mounted file, or
#   FT_HF_REPO=unsloth/Qwen3.8-27B-GGUF
#   FT_HF_FILE=Qwen3.8-27B-Q4_0.gguf           download once into /models
#   HF_TOKEN=...                               for gated repos (optional)
set -eu
if [ -z "${FT_MODEL:-}" ]; then
  if [ -z "${FT_HF_REPO:-}" ] || [ -z "${FT_HF_FILE:-}" ]; then
    echo "set FT_MODEL=/models/<file>.gguf, or FT_HF_REPO + FT_HF_FILE" >&2
    exit 2
  fi
  FT_MODEL="/models/${FT_HF_FILE}"
  if [ ! -s "$FT_MODEL" ]; then
    echo "downloading ${FT_HF_REPO}/${FT_HF_FILE} -> ${FT_MODEL}" >&2
    AUTH=""
    [ -n "${HF_TOKEN:-}" ] && AUTH="Authorization: Bearer ${HF_TOKEN}"
    curl -fL --retry 5 -C - ${AUTH:+-H "$AUTH"} -o "${FT_MODEL}.part" \
      "${HF_ENDPOINT:-https://huggingface.co}/${FT_HF_REPO}/resolve/main/${FT_HF_FILE}"
    mv "${FT_MODEL}.part" "$FT_MODEL"
  fi
  export FT_MODEL
fi
exec /usr/local/bin/ft-serve "$@"
