#!/bin/bash
# Chay 1 file python tren sandbox Jiker (torch + GPU + checkpoints that).
# Cach dung: bash dev/sandbox_cmd.sh <file.py>
# File chay voi cwd = /marimo/jiker_dev/jiker (ban sao cua repo).
# Exit code cua file python duoc truyen nguyen ve.
set -e
PYFILE="$1"
if [ -z "$PYFILE" ] || [ ! -f "$PYFILE" ]; then
  echo "usage: bash dev/sandbox_cmd.sh <file.py>" >&2
  exit 2
fi

EXE="${JK_EXE:-C:/Users/Admin/.agents/skills/marimo-pair/scripts/execute-code.sh}"
URL="${JK_URL:?can bien JK_URL}"
TOKEN="${JK_TOKEN:?can bien JK_TOKEN}"

B64=$(base64 -w0 "$PYFILE")
rm -f /tmp/dw_part_*
printf '%s' "$B64" | split -b 7000 - /tmp/dw_part_

bash "$EXE" --url "$URL" --token "$TOKEN" -c "open('/tmp/dw.b64','w').close()" > /dev/null
for p in /tmp/dw_part_*; do
  CH=$(cat "$p")
  bash "$EXE" --url "$URL" --token "$TOKEN" -c "open('/tmp/dw.b64','a').write('$CH')" > /dev/null
done

bash "$EXE" --url "$URL" --token "$TOKEN" - <<'PYEOF'
import base64, subprocess, sys
code = base64.b64decode(open("/tmp/dw.b64").read()).decode("utf-8")
open("/tmp/dw_cmd.py", "w", encoding="utf-8").write(code)
r = subprocess.run([sys.executable, "/tmp/dw_cmd.py"],
                  capture_output=True, text=True, timeout=1500,
                  cwd="/marimo/jiker_dev/jiker")
sys.stdout.write(r.stdout)
sys.stderr.write(r.stderr)
if r.returncode != 0:
    raise RuntimeError(f"REMOTE_EXIT_{r.returncode}")
PYEOF
