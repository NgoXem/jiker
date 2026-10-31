"""Chay TREN sandbox: phuc hoi pipeline sau relaunch (Stage 1 -> Stage 2).

Cach dung: python recovery_chain.py  (nen chay detached voi logs vao
/marimo/jiker_run/recovery.log)

Luu y: neu corpus (/marimo/ncm_vi/raw) dang rong, DUNG chay script nay
truoc khi tai lai corpus - lan chay voi 0 story se ghi cache
texts.json RONG va doc hai cac lan sau (phai xoa /marimo/jiker_run).
"""
import subprocess
import sys
import time
from pathlib import Path

V = Path("/marimo/jiker_dev")
LOGS = Path("/marimo/jiker_run/logs")
LOGS.mkdir(parents=True, exist_ok=True)


def is_running(script):
    r = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True)
    return script in r.stdout


def wait_for(script, timeout_s=3 * 3600):
    t0 = time.time()
    while is_running(script):
        if time.time() - t0 > timeout_s:
            sys.exit(f"timeout waiting {script}")
        time.sleep(60)


print("launching jiker_stage1_vi.py ...", flush=True)
log1 = open(LOGS / "stage1.log", "w")
p1 = subprocess.Popen([sys.executable, str(V / "scripts/jiker_stage1_vi.py")],
                      stdout=log1, stderr=subprocess.STDOUT, start_new_session=True)
p1.wait()
print(f"stage1 exited {p1.returncode}", flush=True)
if not Path("/marimo/jiker_run/ckpt/tokenizer_best.pt").exists():
    sys.exit("ERROR: stage1 khong tao duoc tokenizer_best.pt")

print("stage1 OK -> launching jiker_stage2_vi.py ...", flush=True)
log2 = open(LOGS / "stage2.log", "w")
p2 = subprocess.Popen([sys.executable, str(V / "scripts/jiker_stage2_vi.py")],
                      stdout=log2, stderr=subprocess.STDOUT, start_new_session=True)
p2.wait()
print(f"stage2 exited {p2.returncode}. RECOVERY DONE", flush=True)
