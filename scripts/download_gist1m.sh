#!/usr/bin/env bash
# Download and extract the public GIST1M dataset (Texmex / IRISA).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${ROOT}/datasets"
TMP="${DATA}/temp"
GIST="${DATA}/gist"
URL="ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz"

mkdir -p "${TMP}" "${GIST}"

if [[ -f "${GIST}/gist_base.fvecs" && -f "${GIST}/gist_query.fvecs" ]]; then
  echo "GIST1M already present under ${GIST}"
  exit 0
fi

ARCHIVE="${TMP}/gist.tar.gz"
if [[ ! -f "${ARCHIVE}" ]]; then
  echo "Downloading GIST1M from ${URL}"
  if command -v wget >/dev/null 2>&1; then
    wget -O "${ARCHIVE}" "${URL}"
  elif command -v curl >/dev/null 2>&1; then
    curl -L -o "${ARCHIVE}" "${URL}"
  else
    echo "Need wget or curl to download GIST1M." >&2
    exit 1
  fi
fi

echo "Extracting..."
tar -xzf "${ARCHIVE}" -C "${TMP}"

if [[ -d "${TMP}/gist" ]]; then
  cp -f "${TMP}/gist/"*.fvecs "${GIST}/" 2>/dev/null || true
  cp -f "${TMP}/gist/"*.ivecs "${GIST}/" 2>/dev/null || true
fi
cp -f "${TMP}/"*.fvecs "${GIST}/" 2>/dev/null || true

if [[ ! -f "${GIST}/gist_base.fvecs" ]]; then
  echo "Could not find gist_base.fvecs after extraction. Contents of ${TMP}:" >&2
  find "${TMP}" -maxdepth 3 -type f | head -50 >&2
  exit 1
fi

echo "GIST1M ready at ${GIST}"
ls -lh "${GIST}"
