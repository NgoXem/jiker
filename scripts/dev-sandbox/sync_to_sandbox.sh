#!/bin/bash
# Dong bo repo jiker (may nay) sang sandbox: xoa ban sao cu, giai nen ban moi.
# Khong cham toi /marimo/jiker_run (checkpoints + metrics + du lieu train).
# Cach dung: bash dev/sync_to_sandbox.sh
set -e
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
EXE="${JK_EXE:-C:/Users/Admin/.agents/skills/marimo-pair/scripts/execute-code.sh}"
URL="${JK_URL:?can bien JK_URL}"
TOKEN="${JK_TOKEN:?can bien JK_TOKEN}"

cd "$WS"
tar --exclude='jiker/.git' --exclude='__pycache__' --exclude='*.pyc' \
    --exclude='*.pdf' --exclude='jiker/test_run' --exclude='jiker/checkpoints' \
    -czf /tmp/jk_sync.tar.gz jiker
B64=$(base64 -w0 /tmp/jk_sync.tar.gz)

rm -f /tmp/jks_part_*
printf '%s' "$B64" | split -b 7000 - /tmp/jks_part_
bash "$EXE" --url "$URL" --token "$TOKEN" -c "open('/tmp/jks.b64','w').close()" > /dev/null
for p in /tmp/jks_part_*; do
  CH=$(cat "$p")
  bash "$EXE" --url "$URL" --token "$TOKEN" -c "open('/tmp/jks.b64','a').write('$CH')" > /dev/null
done

bash "$EXE" --url "$URL" --token "$TOKEN" - <<'PYEOF'
import base64, os, shutil, subprocess
data = base64.b64decode(open("/tmp/jks.b64").read())
open("/tmp/jk_sync.tar.gz", "wb").write(data)
if os.path.isdir("/marimo/jiker_dev/jiker"):
    shutil.rmtree("/marimo/jiker_dev/jiker")
os.makedirs("/marimo/jiker_dev", exist_ok=True)
r = subprocess.run(["tar", "-xzf", "/tmp/jk_sync.tar.gz", "-C", "/marimo/jiker_dev"])
print("SYNC_OK" if r.returncode == 0 else "SYNC_FAIL")
if r.returncode != 0:
    raise RuntimeError("SYNC_FAIL")
PYEOF
