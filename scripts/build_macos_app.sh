#!/usr/bin/env bash
# Crea "Local Whisper.app" (finestra nativa macOS) e la installa in /Applications
# (o ~/Applications se /Applications non è scrivibile).
# L'app usa questa cartella del progetto: .venv, modelli e storico restano qui.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
APP_NAME="Local Whisper"
ICON="$ROOT/assets/LocalWhisper.icns"
VERSION="$(cd "$ROOT" && git describe --tags --always 2>/dev/null || echo dev)"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Questo script crea un'app macOS: eseguilo su un Mac." >&2
  exit 1
fi

if [[ -n "${1:-}" ]]; then
  DEST="$1"
elif [[ -w /Applications ]]; then
  DEST="/Applications"
else
  DEST="$HOME/Applications"
fi
mkdir -p "$DEST"

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo "Ambiente Python mancante: esegui prima $ROOT/setup.sh" >&2
  exit 1
fi
if ! "$ROOT/.venv/bin/python" -c "import webview" >/dev/null 2>&1; then
  echo "pywebview non installato nel .venv: esegui $ROOT/setup.sh" >&2
  exit 1
fi

echo "Compilo l'interfaccia..."
(cd "$ROOT/frontend" && npm run build >/dev/null)

APP="$DEST/$APP_NAME.app"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
TMP_APP="$TMP_DIR/$APP_NAME.app"
mkdir -p "$TMP_APP/Contents/MacOS" "$TMP_APP/Contents/Resources"

cat >"$TMP_APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDisplayName</key><string>$APP_NAME</string>
  <key>CFBundleName</key><string>$APP_NAME</string>
  <key>CFBundleExecutable</key><string>LocalWhisper</string>
  <key>CFBundleIconFile</key><string>LocalWhisper</string>
  <key>CFBundleIdentifier</key><string>it.lucamiotti.local-whisper</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

cat >"$TMP_APP/Contents/MacOS/LocalWhisper" <<LAUNCHER
#!/usr/bin/env bash
# Finder non carica il profilo della shell: aggiungi Homebrew per ffmpeg e whisper-cli.
export PATH="/opt/homebrew/bin:/usr/local/bin:\$PATH"
ROOT="$ROOT"
if [[ ! -x "\$ROOT/.venv/bin/python" ]]; then
  osascript -e 'display alert "Local Whisper" message "Progetto non trovato in $ROOT. Ricrea l app con scripts/build_macos_app.sh."'
  exit 1
fi
mkdir -p "\$ROOT/logs"
cd "\$ROOT"
exec "\$ROOT/.venv/bin/python" -m backend.desktop >>"\$ROOT/logs/app.log" 2>&1
LAUNCHER
chmod +x "$TMP_APP/Contents/MacOS/LocalWhisper"

if [[ -f "$ICON" ]]; then
  cp "$ICON" "$TMP_APP/Contents/Resources/LocalWhisper.icns"
fi

rm -rf "$APP"
mv "$TMP_APP" "$APP"
# Aggiorna la cache delle icone di Finder/Dock.
touch "$APP"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP" >/dev/null 2>&1 || true

echo "Creata: $APP"
echo "Aprila dal Launchpad o con: open \"$APP\""
