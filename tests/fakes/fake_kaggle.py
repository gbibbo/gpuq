"""Stands in for the Kaggle CLI in the tests. A pushed kernel runs the notebook's cell with this Python,
detached, with its output in FAKE_STATE/kaggle/log.txt.

    FAKE_STATE                  folder for this fake's bookkeeping
    FAKE_KAGGLE_NO_QUOTA=1      push fails as when the weekly GPU quota is spent
    FAKE_KAGGLE_CUT=N           the N-th run dies before printing anything (status ERROR)
    FAKE_KAGGLE_TRACEBACK_KB=N  a failed run ends with N KB of traceback, as IPython prints after SystemExit
    FAKE_KAGGLE_QUEUED=N        a pushed run waits in Kaggle's queue (status QUEUED) for N status calls, then
                                starts; N=-1 keeps it there. FAKE_STATE/kaggle/cancel stands for Cancel run

`kernels delete` stops the run, queued or running, and the kernel is gone until the next push, as on Kaggle.
"""
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

state = Path(os.environ["FAKE_STATE"]) / "kaggle"
state.mkdir(parents=True, exist_ok=True)
book = state / "book.json"
data = json.loads(book.read_text()) if book.exists() else {"runs": 0, "calls": []}
args = sys.argv[1:]
data["calls"].append(" ".join(args[:2]))


def save():
    book.write_text(json.dumps(data))


RUNNER = r'''
import json, subprocess, sys
p = json.loads(sys.argv[1])
with open(p["log"], "w", encoding="utf-8") as log:
    rc = 1 if p["cut"] else subprocess.call([sys.executable, p["script"]], stdout=log, stderr=subprocess.STDOUT)
    if rc and not p["cut"] and p["traceback_kb"]:
        log.write("SystemExit                    Traceback (most recent call last)\n" * (p["traceback_kb"] * 16))
open(p["rc"], "w").write(str(rc))
'''


def launch(run):
    kw = ({"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
          if os.name == "nt" else {"start_new_session": True})
    p = subprocess.Popen([sys.executable, "-c", RUNNER, json.dumps(run)], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
    data["pid"] = p.pid


def kill(pid):
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
    else:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


if args[:2] == ["kernels", "push"]:
    folder = Path(args[args.index("-p") + 1])
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    if meta["enable_gpu"] and os.environ.get("FAKE_KAGGLE_NO_QUOTA"):
        save()
        print("409 Conflict: Maximum weekly GPU quota of 30.00 hours reached.")
        sys.exit(1)
    nb = json.loads((folder / meta["code_file"]).read_text(encoding="utf-8"))
    data["runs"] += 1
    data.pop("deleted", None)
    data["last_meta"] = meta
    save()
    script = state / "run.py"
    script.write_text(nb["cells"][0]["source"], encoding="utf-8")
    for f in ("log.txt", "rc.txt"):
        (state / f).unlink(missing_ok=True)
    cut = str(data["runs"]) == os.environ.get("FAKE_KAGGLE_CUT")
    run = {"log": str(state / "log.txt"), "rc": str(state / "rc.txt"), "script": str(script), "cut": cut,
           "traceback_kb": int(os.environ.get("FAKE_KAGGLE_TRACEBACK_KB", "0"))}
    (state / "cancel").unlink(missing_ok=True)
    if os.environ.get("FAKE_KAGGLE_QUEUED"):
        data["queued"] = {"run": run, "left": int(os.environ["FAKE_KAGGLE_QUEUED"])}
    else:
        launch(run)
    save()
    print(f"Kernel version {data['runs']} successfully pushed.  Please check progress at https://www.kaggle.com/code/x")
elif args[:2] == ["kernels", "delete"]:
    data.pop("queued", None)
    if data.get("pid"):
        kill(data.pop("pid"))
    data["deleted"] = True
    save()
    print(f"Kernel {args[2]} deleted successfully")
elif data.get("deleted") and args[:2] in (["kernels", "status"], ["kernels", "logs"], ["kernels", "output"]):
    save()
    print(f"Cannot access kernel '{args[2]}' (Permission 'kernels.get' was denied).")
    sys.exit(1)
elif args[:2] == ["kernels", "status"]:
    q = data.get("queued")
    if q and (state / "cancel").exists():
        data.pop("queued")
        status = "CANCEL_ACKNOWLEDGED"
    elif q and q["left"] != 0:
        q["left"] -= 1 if q["left"] > 0 else 0
        status = "QUEUED"
    else:
        if q:
            data.pop("queued")
            launch(q["run"])
            save()
        rc = state / "rc.txt"
        status = "RUNNING" if not rc.exists() else ("COMPLETE" if rc.read_text().strip() == "0" else "ERROR")
    save()
    print(f'{args[2]} has status "KernelWorkerStatus.{status}"')
elif args[:2] == ["kernels", "output"]:
    save()
    dest = Path(args[args.index("-p") + 1])
    dest.mkdir(parents=True, exist_ok=True)
    text = (state / "log.txt").read_text(encoding="utf-8") if (state / "log.txt").exists() else ""
    (dest / "gpuq-launcher.log").write_text(json.dumps([{"stream_name": "stdout", "time": 1.0, "data": text}]))
    print("Output file downloaded")
elif args[:2] == ["kernels", "logs"]:  # the real CLI prints the session log as a JSON list
    save()
    text = (state / "log.txt").read_text(encoding="utf-8") if (state / "log.txt").exists() else ""
    print(json.dumps([{"stream_name": "stdout", "time": 1.0, "data": text}]) if text else "")
else:
    save()
    print("unknown")
    sys.exit(2)
