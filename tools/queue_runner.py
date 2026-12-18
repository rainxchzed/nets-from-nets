"""Runs experiment jobs one after another, so work can be queued on one GPU.

    python queue_runner.py

Leave it running in its own PowerShell window (with .venv-gpu active). It checks queue/queue.txt
every 30 seconds and runs each line it hasn't run yet, in order, one at a time:
  - only lines of the form  python <script>.py <args>  where <script>.py is in this folder
  - no shell is involved, so a line can't do anything except run that script
  - output goes to queue/logs/<job number>.log, status to queue/done.txt and queue/status.txt
Stop it any time with Ctrl+C; a job that was cut off runs again next time.
"""
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
QUEUE = os.path.join(HERE, "queue", "queue.txt")
DONE = os.path.join(HERE, "queue", "done.txt")
STATUS = os.path.join(HERE, "queue", "status.txt")
LOGS = os.path.join(HERE, "queue", "logs")
os.makedirs(LOGS, exist_ok=True)


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def write_status(text):
    with open(STATUS, "w", encoding="utf-8") as f:
        f.write(f"{now()} {text}\n")


def done_lines():
    if not os.path.exists(DONE):
        return set()
    with open(DONE, encoding="utf-8") as f:
        return {line.split("\t", 2)[2].rstrip("\n") for line in f if line.count("\t") >= 2}


def jobs():
    if not os.path.exists(QUEUE):
        return []
    with open(QUEUE, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]


def check(line):
    parts = shlex.split(line)
    if len(parts) < 2 or parts[0] != "python" or not parts[1].endswith(".py"):
        return None, "not of the form: python <script>.py ..."
    script = os.path.normpath(os.path.join(HERE, parts[1]))
    if os.path.dirname(script) != HERE or not os.path.exists(script):
        return None, f"{parts[1]} is not a script in this folder"
    return [sys.executable, script] + parts[2:], None


print(f"{now()} queue runner started, watching {QUEUE}")
while True:
    finished = done_lines()
    todo = [j for j in jobs() if j not in finished]
    if not todo:
        write_status("idle, waiting for jobs")
        time.sleep(30)
        continue
    line = todo[0]
    n = len(finished) + 1
    cmd, err = check(line)
    if err:
        print(f"{now()} skipped: {line} ({err})")
        with open(DONE, "a", encoding="utf-8") as f:
            f.write(f"{now()}\trejected: {err}\t{line}\n")
        continue
    print(f"{now()} job {n}: {line}")
    write_status(f"running job {n}: {line}")
    t0 = time.time()
    with open(os.path.join(LOGS, f"{n:03d}.log"), "w", encoding="utf-8") as log:
        log.write(f"# {line}\n")
        log.flush()
        code = subprocess.call(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    mins = (time.time() - t0) / 60
    print(f"{now()} job {n} finished with code {code} after {mins:.1f} min")
    with open(DONE, "a", encoding="utf-8") as f:
        f.write(f"{now()}\tcode {code}, {mins:.1f} min, log {n:03d}.log\t{line}\n")
