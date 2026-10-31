"""Chay TREN sandbox: backup checkpoints + metrics len GitHub Release.

Bien moi truong:
  GH_TOKEN  (bat buoc) - GitHub token co quyen ghi repo
  GH_REPO   (mac dinh: NgoXem/jiker)
  BACKUP_TAG (mac dinh: model-backup)

Cach dung:
  python backup_to_github.py [file1 file2 ...]
Khong truyen file se upload bo mac dinh: tokenizer + vocab + metrics
Stage 1. Asset trung ten se BI XOA roi upload lai (luon la phien moi).

Vi du upload generator sau khi Stage 2 xong:
  python backup_to_github.py /marimo/jiker_run/ckpt/generator_best.pt \
      /marimo/jiker_run/metrics_stage2.jsonl
"""
import json
import os
import sys
import urllib.error
import urllib.request

TOKEN = os.environ.get("GH_TOKEN")
REPO = os.environ.get("GH_REPO", "NgoXem/jiker")
TAG = os.environ.get("BACKUP_TAG", "model-backup")

if not TOKEN:
    sys.exit("can bien moi truong GH_TOKEN")

DEFAULT = [
    "/marimo/jiker_run/ckpt/tokenizer_best.pt",
    "/marimo/jiker_run/bpe/vocab.json",
    "/marimo/jiker_run/metrics_stage1.jsonl",
]


def api(method, path, data=None, ctype="application/json", base="https://api.github.com"):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(
        f"{base}{path}", data=body, method=method,
        headers={
            "Authorization": f"Bearer {TOKEN}",
            "Accept": "application/vnd.github+json",
            "Content-Type": ctype,
        },
    )
    with urllib.request.urlopen(req) as r:
        txt = r.read()
    return json.loads(txt) if txt else {}


# 1. Lay hoac tao release theo tag
try:
    rel = api("GET", f"/repos/{REPO}/releases/tags/{TAG}")
except urllib.error.HTTPError:
    rel = api("POST", f"/repos/{REPO}/releases", {
        "tag_name": TAG,
        "name": "Model backup (auto tu sandbox)",
        "body": "Checkpoints + metrics Jiker - upload tu dong tu sandbox GPU.",
    })
rel_id = rel["id"]
print(f"release {TAG} id={rel_id}")

files = sys.argv[1:] or [f for f in DEFAULT if os.path.exists(f)]
if not files:
    sys.exit("khong co file nao ton tai trong bo mac dinh")

for path in files:
    if not os.path.exists(path):
        print(f"  BO QUA (khong ton tai): {path}")
        continue
    name = os.path.basename(path)
    # Xoa asset cu trung ten de luon giu phien moi nhat
    for a in rel.get("assets", []):
        if a["name"] == name:
            api("DELETE", f"/repos/{REPO}/releases/assets/{a['id']}")
            print(f"  da xoa asset cu: {name}")
    data = open(path, "rb").read()
    req = urllib.request.Request(
        f"https://uploads.github.com/repos/{REPO}/releases/{rel_id}/assets?name={name}",
        data=data, method="POST",
        headers={
            "Authorization": f"Bearer {TOKEN}",
            "Content-Type": "application/octet-stream",
        },
    )
    with urllib.request.urlopen(req) as r:
        up = json.loads(r.read())
    print(f"  uploaded {name}: {up.get('size', 0) / 1e6:.1f} MB")

print("BACKUP_DONE")
