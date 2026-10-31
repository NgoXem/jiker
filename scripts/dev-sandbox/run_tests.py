"""Chay day du 4 bo test cua Jiker tren sandbox (torch that, GPU neu can).

Chay boi: bash dev/sandbox_cmd.sh dev/run_tests.py
Exit code 0 = tat ca PASS.
"""
import subprocess
import sys

TESTS = [
    "tests/test_tokenizer.py",
    "tests/test_generator.py",
    "tests/test_memory.py",
    "tests/test_pipeline.py",
]

rc = 0
for t in TESTS:
    r = subprocess.run([sys.executable, t], capture_output=True, text=True, timeout=1200)
    status = "PASS" if r.returncode == 0 else "FAIL"
    print(f"=== {t}: {status} ===")
    tail = r.stdout[-1200:]
    if tail.strip():
        print(tail)
    if r.returncode != 0:
        print(r.stderr[-1200:])
        rc = 1

print("ALL_TESTS_PASS" if rc == 0 else "SOME_TESTS_FAILED")
sys.exit(rc)
