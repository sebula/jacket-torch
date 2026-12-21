#!/bin/sh
# clean_paths.sh WHEEL PYTHON: takes the build machine's own folders out of a wheel's libraries. CMake and the
# toolkit put the runner's folders (the SDK's toolkit under ~/Library/Caches) in as rpaths; on a user's Mac they
# point nowhere at best, or at someone else's files. Every LC_RPATH that isn't relative (@loader_path, ...) or
# Jacket's runtime folder goes; the libraries changed are signed again ad hoc, as the linker signed them. Then
# it fails if any library still names a path outside the system, the wheel or Jacket's runtime folder.
set -eu
WHL=$1; PY=$2
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
"$PY" -m wheel unpack -d "$T" "$WHL" >/dev/null
D=$(ls -d "$T"/*/)
find "$D" -type f \( -name '*.dylib' -o -name '*.so' \) > "$T/libs"
n=0
while IFS= read -r f; do
  otool -l "$f" | awk '/cmd LC_RPATH/ { getline; getline; sub(/^ *path /, ""); sub(/ \(offset [0-9]+\)$/, ""); print }' > "$T/rp"
  changed=0
  while IFS= read -r p; do
    case "$p" in
      @*|"/Library/Application Support/Jacket/"*) ;;
      *) install_name_tool -delete_rpath "$p" "$f"; changed=1 ;;
    esac
  done < "$T/rp"
  [ $changed = 0 ] || { codesign -f -s - "$f" 2>/dev/null; n=$((n + 1)); }
done < "$T/libs"
echo "build machine's rpaths taken out of $n libraries"
# (a library's own name, its LC_ID_DYLIB, is no dependency: delocate names bundled ones /DLC/<pkg>/.dylibs/...)
bad=$(while IFS= read -r f; do id=$(otool -D "$f" | sed -n 2p)
    otool -L "$f" | sed 1d | awk -v id="$id" '{ l = $0; sub(/^[ \t]+/, "", l); sub(/ \(compatibility.*$/, "", l); if (l != id) print }'
  done < "$T/libs" | grep -v -E '^\s+(/usr/lib/|/System/|@rpath/|@loader_path/|/Library/Application Support/Jacket/)' || true)
left=$(tr '\n' '\0' < "$T/libs" | xargs -0 otool -l | grep -A2 'cmd LC_RPATH' | grep ' path ' |
  grep -v -E ' path (@|/Library/Application Support/Jacket/)' || true)
[ -z "$bad$left" ] || { echo "paths of the build machine:"; echo "$bad"; echo "$left"; exit 1; }
rm -f "$WHL"
"$PY" -m wheel pack -d "$(dirname "$WHL")" "$D" >/dev/null
