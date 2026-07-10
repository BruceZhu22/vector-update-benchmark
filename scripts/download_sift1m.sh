#!/usr/bin/env bash
# Download and extract the public SIFT1M dataset (Texmex / IRISA).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${ROOT}/datasets"
TMP="${DATA}/temp"
SIFT="${DATA}/sift"
URL="ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"

mkdir -p "${TMP}" "${SIFT}"

if [[ -f "${SIFT}/sift_base.fvecs" && -f "${SIFT}/sift_query.fvecs" ]]; then
  echo "SIFT1M already present under ${SIFT}"
  exit 0
fi

ARCHIVE="${TMP}/sift.tar.gz"
if [[ ! -f "${ARCHIVE}" ]]; then
  echo "Downloading SIFT1M from ${URL}"
  if command -v wget >/dev/null 2>&1; then
    wget -O "${ARCHIVE}" "${URL}"
  elif command -v curl >/dev/null 2>&1; then
    curl -L -o "${ARCHIVE}" "${URL}"
  else
    echo "Need wget or curl to download SIFT1M." >&2
    exit 1
  fi
fi

echo "Extracting..."
tar -xzf "${ARCHIVE}" -C "${TMP}"

# Texmex archive extracts to a 'sift' directory
if [[ -d "${TMP}/sift" ]]; then
  cp -f "${TMP}/sift/"*.fvecs "${SIFT}/" 2>/dev/null || true
  cp -f "${TMP}/sift/"*.ivecs "${SIFT}/" 2>/dev/null || true
fi

# Some layouts place files directly under temp
cp -f "${TMP}/"*.fvecs "${SIFT}/" 2>/dev/null || true

if [[ ! -f "${SIFT}/sift_base.fvecs" ]]; then
  echo "Could not find sift_base.fvecs after extraction. Contents of ${TMP}:" >&2
  find "${TMP}" -maxdepth 3 -type f | head -50 >&2
  exit 1
fi

echo "SIFT1M ready at ${SIFT}"
ls -lh "${SIFT}"
