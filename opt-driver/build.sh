#!/usr/bin/env bash
set -euo pipefail

# Allow overrides from environment (set in Dockerfile)
LLVM_CONFIG="${LLVM_CONFIG:-llvm-config-17}"
CXX="${CXX:-clang++-17}"
OUT_DIR="${OUT_DIR:-dist}"

# Sources → outputs (name without lib*.so if you prefer)
declare -A TARGETS=(
  ["ApplyPeepholes.cpp"]="libapply_peeps.so"
  ["AssignBBId.cpp"]="libassign_bbid.so"
  ["DumpIRSlice.cpp"]="dump_ir_slice.so"
)

mkdir -p "$OUT_DIR"

# Print tool versions for sanity
"$LLVM_CONFIG" --version
"$CXX" --version

CXXFLAGS=$("$LLVM_CONFIG" --cxxflags)
LDFLAGS=$("$LLVM_CONFIG" --ldflags)
LIBS=$("$LLVM_CONFIG" --libs --system-libs core analysis passes)

# Common flags
COMMON="-fPIC -shared -O3 -DNDEBUG -std=c++17 -I$("$LLVM_CONFIG" --includedir)"

for SRC in "${!TARGETS[@]}"; do
  OUT="$OUT_DIR/${TARGETS[$SRC]}"
  echo "Building $SRC -> $OUT"
  "$CXX" $COMMON $CXXFLAGS "$SRC" -o "$OUT" $LDFLAGS $LIBS
done

echo "Built artifacts in: $OUT_DIR/"
ls -l "$OUT_DIR"
