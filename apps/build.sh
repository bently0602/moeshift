#!/bin/sh
# Build the engine and the eight MoEShift apps into build/apps/ (at the repository root):
#   MoEShift Flash Next.app         Qwen 3.8 Flash Next, port 8080
#   MoEShift A3B.app                Qwen3.6 35B A3B, port 8081
#   MoEShift Flash Next Coder.app   Qwen 3.8 Flash Next Coder, port 8082
#   MoEShift Inkling.app            Inkling 2 Mini, port 8083
#   MoEShift Qwen4.app              Qwen4 35B A3B, port 8084
#   MoEShift Inkling Unbound.app    Inkling 2 Mini Unbound (nokeep), port 8085
#   MoEShift Qwen4 Unbound.app      Qwen4 35B A3B Unbound (nokeep), port 8086
#   MoEShift NemoChonk.app         NemoChonk Nano 95B A7B Preview, port 8087
# Each bundle holds the moeshift binary and a copy of configs/moeshift.json, the tuned profiles.
# Needs only the Apple Command Line Tools and CMake (no Xcode). The apps are signed for this Mac
# only (ad hoc); copy them to /Applications if you like, or pass --install.
#
# Usage: apps/build.sh [--skip-engine] [--install]
#   --skip-engine  reuse build/bin/moeshift instead of running scripts/build-moeshift.sh
#   --install      also replace the eight apps in /Applications with the new builds; stops before
#                  copying anything if one of them (or its engine) is running there
set -eu

skip_engine=0
install=0
for arg in "$@"; do
  case "$arg" in
    --skip-engine) skip_engine=1 ;;
    --install) install=1 ;;
    *) echo "usage: apps/build.sh [--skip-engine] [--install]" >&2; exit 2 ;;
  esac
done

cd "$(dirname "$0")/.."
root="$(pwd)"
out="$root/build/apps"
apps="MoEShift Flash Next
MoEShift A3B
MoEShift Flash Next Coder
MoEShift Inkling
MoEShift Qwen4
MoEShift Inkling Unbound
MoEShift Qwen4 Unbound
MoEShift NemoChonk"

if [ "$skip_engine" = 0 ]; then
  scripts/build-moeshift.sh
fi
[ -x build/bin/moeshift ] || { echo "build/bin/moeshift is missing; run without --skip-engine" >&2; exit 1; }

swift build -c release --package-path apps
bin="$(swift build -c release --package-path apps --show-bin-path)"
version="$(git describe --always --dirty 2>/dev/null || echo unknown)"
mkdir -p "$out"

make_app() {
  exe="$1"; name="$2"; id="$3"
  app="$out/$name.app"
  rm -rf "$app"
  mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
  cp "$bin/$exe" "$app/Contents/MacOS/$exe"
  cp build/bin/moeshift "$app/Contents/MacOS/moeshift"
  cp configs/moeshift.json "$app/Contents/Resources/moeshift.json"
  cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>$exe</string>
  <key>CFBundleIdentifier</key><string>$id</string>
  <key>CFBundleName</key><string>$name</string>
  <key>CFBundleDisplayName</key><string>$name</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSSupportsAutomaticTermination</key><false/>
</dict>
</plist>
EOF
  codesign --force --sign - "$app/Contents/MacOS/moeshift"
  codesign --force --sign - "$app"
  echo "Built $app"
}

make_app FlashNextApp "MoEShift Flash Next" local.moeshift.flashnext
make_app A3BApp "MoEShift A3B" local.moeshift.a3b
make_app FlashNextCoderApp "MoEShift Flash Next Coder" local.moeshift.flashnextcoder
make_app InklingApp "MoEShift Inkling" local.moeshift.inkling
make_app Qwen4App "MoEShift Qwen4" local.moeshift.qwen4
make_app InklingUnboundApp "MoEShift Inkling Unbound" local.moeshift.inklingunbound
make_app Qwen4UnboundApp "MoEShift Qwen4 Unbound" local.moeshift.qwen4unbound
make_app NemoChonkApp "MoEShift NemoChonk" local.moeshift.nemochonk

if [ "$install" = 1 ]; then
  # Replacing a bundle under a running app or engine would break it, so check all eight first.
  IFS='
'
  running=0
  for name in $apps; do
    if pgrep -f "/Applications/$name.app/Contents/MacOS/" >/dev/null; then
      echo "$name is running from /Applications; quit it (and stop its engine) first" >&2
      running=1
    fi
  done
  [ "$running" = 0 ] || { echo "Nothing was installed." >&2; exit 1; }
  for name in $apps; do
    rm -rf "/Applications/$name.app"
    ditto "$out/$name.app" "/Applications/$name.app"
    echo "Installed /Applications/$name.app"
  done
fi
