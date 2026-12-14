#!/usr/bin/env bash
# Downloads the ADE corpus files into data/raw/ and checks they are the expected versions.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="https://raw.githubusercontent.com/trunghlt/AdverseDrugReaction/master/ADE-Corpus-V2"
mkdir -p data/raw

fetch() {
  local name="$1" want="$2" path="data/raw/$1"
  [ -f "$path" ] || curl -fsSL "$BASE/$name" -o "$path"
  local got
  got=$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$path")
  if [ "$got" != "$want" ]; then
    echo "Checksum mismatch: $path" >&2
    exit 1
  fi
  echo "OK $path"
}

fetch DRUG-AE.rel 542cdc483ccc94927762eaf2c9a8ecac49a6c10037dda2895be6a6e20160f75a
fetch ADE-NEG.txt 8f506c159042ce354fbf26981dc39971dde8f09b1158d94106eab1e516e53fcf
