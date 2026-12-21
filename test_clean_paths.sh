#!/bin/bash
# test_clean_paths.sh [PYTHON]: clean_paths.sh on tiny wheels, on a Mac, in seconds (the check job of build.yml,
# before the long jobs): what it must let through, what it must take out, what it must refuse.
#   ok:   a library named @rpath/..., one whose own name is an absolute path (as delocate names bundled ones), one
#         linked to it by @rpath, with an rpath of the build machine (taken out) and @loader_path (kept)
#   dlc:  a module linked to a bundled library by its /DLC/ name: made relative
#   bad:  a library linked to another by a build machine path: clean_paths.sh must fail
set -euo pipefail
PY=${1:-python3}
HERE=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
"$PY" -m pip install -q wheel

wheel() {   # wheel NAME: an empty wheel folder $T/NAME-1.0 with its dist-info
  local d=$T/$1-1.0
  mkdir -p "$d/$1" "$d/$1-1.0.dist-info"
  printf 'Metadata-Version: 2.1\nName: %s\nVersion: 1.0\n' "$1" > "$d/$1-1.0.dist-info/METADATA"
  printf 'Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: false\nTag: py3-none-macosx_14_0_arm64\n' > "$d/$1-1.0.dist-info/WHEEL"
  : > "$d/$1-1.0.dist-info/RECORD"
  echo "$d"
}
echo 'int a(void) { return 1; }' > "$T/a.c"
echo 'int a(void); int b(void) { return a() + 1; }' > "$T/b.c"

# ok
d=$(wheel ok)
cc -dynamiclib "$T/a.c" -o "$d/ok/liba.dylib" -install_name /DLC/ok/.dylibs/liba.dylib
cc -dynamiclib "$T/a.c" -o "$d/ok/libr.dylib" -install_name @rpath/libr.dylib
cc -dynamiclib "$T/b.c" -o "$d/ok/libb.so" -L"$d/ok" -lr -install_name @rpath/libb.so \
  -Wl,-rpath,"$T/build-machine/lib" -Wl,-rpath,@loader_path
"$PY" -m wheel pack -d "$T" "$d" >/dev/null
sh "$HERE/clean_paths.sh" "$T"/ok-1.0-*.whl "$PY"
"$PY" -m wheel unpack -d "$T/ok-out" "$T"/ok-1.0-*.whl >/dev/null
rp=$(otool -l "$T"/ok-out/ok-1.0/ok/libb.so | grep -A2 LC_RPATH | sed -n 's/^ *path \(.*\) (offset.*/\1/p')
[ "$rp" = "@loader_path" ] || { echo "FAIL: rpaths left: $rp"; exit 1; }
codesign -v "$T"/ok-out/ok-1.0/ok/libb.so || { echo "FAIL: libb.so not signed again"; exit 1; }

# dlc: a module linked to a bundled library by delocate's absolute name for it (torchvision 0.29.2's image module,
# run 50875283088): the link becomes @loader_path/.dylibs/...
d=$(wheel dlc)
mkdir -p "$d/dlc/.dylibs" "$T/DLC/dlc/.dylibs"
cc -dynamiclib "$T/a.c" -o "$d/dlc/.dylibs/liba.dylib" -install_name /DLC/dlc/.dylibs/liba.dylib
cp "$d/dlc/.dylibs/liba.dylib" "$T/DLC/dlc/.dylibs/liba.dylib"
cc -bundle "$T/b.c" -o "$d/dlc/image.so" "$T/DLC/dlc/.dylibs/liba.dylib"
install_name_tool -change "$T/DLC/dlc/.dylibs/liba.dylib" /DLC/dlc/.dylibs/liba.dylib "$d/dlc/image.so" 2>/dev/null
"$PY" -m wheel pack -d "$T" "$d" >/dev/null
sh "$HERE/clean_paths.sh" "$T"/dlc-1.0-*.whl "$PY"
"$PY" -m wheel unpack -d "$T/dlc-out" "$T"/dlc-1.0-*.whl >/dev/null
otool -L "$T"/dlc-out/dlc-1.0/dlc/image.so | grep -q '@loader_path/.dylibs/liba.dylib' || { echo "FAIL: /DLC/ link left"; exit 1; }
codesign -v "$T"/dlc-out/dlc-1.0/dlc/image.so || { echo "FAIL: image.so not signed again"; exit 1; }

# bad
d=$(wheel bad)
cc -dynamiclib "$T/a.c" -o "$T/liba.dylib" -install_name "$T/liba.dylib"
cc -dynamiclib "$T/b.c" -o "$d/bad/libb.so" "$T/liba.dylib"
"$PY" -m wheel pack -d "$T" "$d" >/dev/null
if sh "$HERE/clean_paths.sh" "$T"/bad-1.0-*.whl "$PY" >/dev/null 2>&1; then
  echo "FAIL: a link to $T/liba.dylib got through"; exit 1
fi
echo "clean_paths.sh: ok"
