"""The whole dispatcher against fake Colab and Kaggle CLIs, with bare git repos playing GitHub.
Jobs really run (on this machine), detached on "Colab" and in the foreground on "Kaggle"."""
import json
import sys
import time

from conftest import FAKES, git, show
from gpuq import dispatcher as D, gitops, vm


def make(world, monkeypatch, settings=None, **timing):
    tmp = world["tmp"]
    repo_dir = tmp / "ops-checkout"
    if not repo_dir.exists():
        git("clone", "-q", str(world["ops"]), str(repo_dir))
    monkeypatch.setenv("FAKE_STATE", str(tmp / "fake"))
    sent = world.setdefault("sent", [])
    monkeypatch.setattr(D.notify, "send", lambda topic, title, msg, **k: sent.append(f"{title}: {msg}") or True)
    t = {"tick_s": 0, "poll_s": 0.2, "watch_s": 0.2, "log_publish_s": 0, "code_check_s": 10 ** 6, "beat_s": 0,
         "poll_failures": 3, "exec_silence_s": 60, **timing}
    kin = tmp / "kaggle" / "input" / "gpuq-credentials"
    kin.mkdir(parents=True, exist_ok=True)
    (kin / vm.CREDENTIALS_FILE).write_text(json.dumps(world["creds"]))  # the attached private dataset
    return D.Dispatcher(settings or world["settings"], repo_dir, tmp / "state", world["secrets"],
                        colab_cmd=[sys.executable, str(FAKES / "fake_colab.py")],
                        kaggle_cmd=[sys.executable, str(FAKES / "fake_kaggle.py")], colab_root=str(tmp / "vm"),
                        kaggle_paths=vm.kaggle_paths(str(tmp / "kaggle" / "working"), str(tmp / "kaggle" / "input"),
                                                     str(tmp / "kaggle" / "scratch")),
                        timing=t, vm_extra={"home": str(tmp / "home"), "install_rclone": False,
                                            "check_internet": False})


def set_queue(world, *entries):
    b = gitops.Branch(str(world["ops"]), "jobs", world["tmp"] / "laptop-jobs", None, backoff_s=0)
    b.publish({"queue.json": json.dumps({"jobs": list(entries)})}, message="queue")


def run_until(d, cond, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        d.step()
        if cond(d.state["jobs"]):
            return
        time.sleep(0.1)
    raise AssertionError("timeout. state: " + json.dumps(d.state, default=str)[:3000])


def statuses(recs, *ids):
    return tuple(recs.get(i, {}).get("status") for i in ids)


def test_jobs_run_on_both_lanes_with_dependencies(world, monkeypatch):
    set_queue(world, {"id": "a", "cmd": "python job.py", "platform": "colab"},
              {"id": "b", "cmd": "python job.py", "platform": "kaggle"},
              {"id": "c", "cmd": "python job.py", "gpu": "CPU", "depends_on": ["a", "b"]})
    d = make(world, monkeypatch)
    run_until(d, lambda r: statuses(r, "a", "b", "c") == ("done",) * 3)
    recs = d.state["jobs"]
    assert (recs["a"]["platform"], recs["b"]["platform"], recs["c"]["platform"]) == ("colab", "kaggle", "kaggle")
    assert all(recs[j]["attempts"] == 1 for j in "abc")
    status = json.loads(show(world["ops"], "runs", "_gpuq/status.json"))
    assert {j: status["jobs"][j]["status"] for j in "abc"} == {"a": "done", "b": "done", "c": "done"}
    for j, where in (("a", "colab"), ("b", "kaggle"), ("c", "kaggle")):
        text = show(world["ops"], "runs", f"{j}/attempt-01.log").decode()
        assert f"job running on {where} attempt 1" in text and "job done" in text and "[gpuq] job finished" in text
        assert "supersecretvalue42" not in text and "secret is ***" in text          # secrets never published
        assert json.loads((world["remote"] / "out" / f"{j}.json").read_text()) == {"job": j}
    assert "supersecretvalue42" not in json.dumps(status) and "ghp_faketoken" not in json.dumps(status)
    kbook = json.loads((world["tmp"] / "fake" / "kaggle" / "book.json").read_text())
    assert "kernels logs" in kbook["calls"] and "kernels output" not in kbook["calls"]   # no slow file download
    kmeta = kbook["last_meta"]
    assert kmeta["enable_gpu"] is False and kmeta["is_private"] is True and kmeta["dataset_sources"] == ["me/gpuq-credentials"]
    assert sum("finished on" in m for m in world["sent"]) == 3
    assert not (world["tmp"] / "vm" / vm.CREDENTIALS_FILE).exists()            # deleted on the VM after reading


def test_cuts_are_relaunched_and_errors_stop_after_max_failures(world, monkeypatch):
    monkeypatch.setenv("FAKE_COLAB_LOSE_START", "1")     # the first Colab VM is lost before the job starts
    monkeypatch.setenv("FAKE_KAGGLE_CUT", "1")           # the first Kaggle run dies without output
    set_queue(world, {"id": "x", "cmd": "python job.py", "platform": "colab"},
              {"id": "y", "cmd": "python job.py --rc 3", "platform": "colab"},
              {"id": "w", "cmd": "python job.py", "platform": "kaggle"},
              {"id": "z", "cmd": "python job.py", "setup": "exit 5", "platform": "kaggle"})
    d = make(world, monkeypatch)
    run_until(d, lambda r: statuses(r, "x", "y", "w", "z") == ("done", "failed", "done", "failed"))
    r = d.state["jobs"]
    assert r["x"]["interruptions"] == 1 and r["x"]["attempts"] == 2
    assert r["w"]["interruptions"] == 1 and r["w"]["attempts"] == 2
    assert r["y"]["failures"] == 2 and r["y"]["last_outcome"] == "job_error"
    assert r["z"]["failures"] == 2 and r["z"]["last_outcome"] == "setup_error"
    assert any("y failed on colab: the job exited" in m for m in world["sent"])
    assert any("z failed on kaggle: its setup exited" in m for m in world["sent"])
    assert "[gpuq] job exited with code 3" in show(world["ops"], "runs", "y/attempt-02.log").decode()


def test_a_kaggle_setup_failure_under_a_long_traceback_is_a_setup_error(world, monkeypatch):
    # On Kaggle IPython prints the SystemExit of a failed setup as a traceback of about 20 KB after gpuq's
    # marker. Classified on the last 6000 characters, a 403 from GitHub was relaunched as a cut.
    monkeypatch.setenv("FAKE_KAGGLE_TRACEBACK_KB", "20")
    set_queue(world, {"id": "s", "cmd": "python job.py", "setup": "exit 5", "platform": "kaggle", "max_failures": 1})
    d = make(world, monkeypatch)
    run_until(d, lambda r: statuses(r, "s") == ("failed",))
    r = d.state["jobs"]["s"]
    assert r["last_outcome"] == "setup_error" and r["attempts"] == 1 and not r.get("interruptions")


def test_colab_without_a_gpu_still_runs_a_cpu_job_queued_behind_a_gpu_job(world, monkeypatch):
    monkeypatch.setenv("FAKE_COLAB_NO_GPU", "1")
    set_queue(world, {"id": "g", "cmd": "python job.py", "platform": "colab"},
              {"id": "c", "cmd": "python job.py", "gpu": "CPU", "platform": "colab"})
    d = make(world, monkeypatch)
    run_until(d, lambda r: statuses(r, "c") == ("done",))
    assert d.state["jobs"]["c"]["platform"] == "colab" and d.state["jobs"]["g"]["status"] == "pending"
    assert d.state["unavailable"]["colab"] > time.time() and d.state.get("no_gpu_since")   # still resting for GPUs
    d.mark_unavailable("colab", 100)                       # a lost login rests the whole lane
    assert not d.available("colab") and not d.available("colab", cpu=True)
    d.mark_unavailable("colab", 100, why="gpu")
    assert not d.available("colab") and d.available("colab", cpu=True)


def test_kaggle_without_gpu_quota_still_runs_cpu_jobs(world, monkeypatch):
    monkeypatch.setenv("FAKE_KAGGLE_NO_QUOTA", "1")
    set_queue(world, {"id": "q", "cmd": "python job.py", "platform": "kaggle"},
              {"id": "k", "cmd": "python job.py", "gpu": "CPU", "platform": "kaggle"})
    d = make(world, monkeypatch)
    run_until(d, lambda r: statuses(r, "k") == ("done",))
    assert d.state["jobs"]["q"]["status"] == "pending" and d.state["unavailable"]["kaggle"] > time.time()


def test_no_gpu_on_colab_sends_an_auto_job_to_kaggle_and_cpu_jobs_skip_colab(world, monkeypatch):
    monkeypatch.setenv("FAKE_COLAB_NO_GPU", "1")
    set_queue(world, {"id": "g", "cmd": "python job.py"})
    d = make(world, monkeypatch)
    run_until(d, lambda r: statuses(r, "g") == ("done",))
    assert d.state["jobs"]["g"]["platform"] == "kaggle" and d.state["jobs"]["g"]["attempts"] == 1
    assert d.state["unavailable"]["colab"] > time.time()     # the Colab lane rests


def test_auto_gpu_jobs_wait_for_a_busy_colab_instead_of_spending_kaggle(world, monkeypatch):
    set_queue(world, {"id": "a", "cmd": "python job.py"}, {"id": "b", "cmd": "python job.py"},
              {"id": "c", "cmd": "python job.py", "gpu": "CPU"})
    d = make(world, monkeypatch)
    run_until(d, lambda r: statuses(r, "a", "b", "c") == ("done", "done", "done"))
    assert d.state["jobs"]["a"]["platform"] == "colab" and d.state["jobs"]["b"]["platform"] == "colab"
    assert d.state["jobs"]["c"]["platform"] == "kaggle"      # CPU spends no GPU quota


def test_kaggle_without_quota_rests_and_notifies(world, monkeypatch):
    monkeypatch.setenv("FAKE_KAGGLE_NO_QUOTA", "1")
    set_queue(world, {"id": "q", "cmd": "python job.py", "platform": "kaggle"})
    d = make(world, monkeypatch)
    for _ in range(3):
        d.step()
    assert d.state["jobs"]["q"]["status"] == "pending" and d.state["unavailable"]["kaggle"] > time.time()
    assert any(m.startswith("Kaggle quota") for m in world["sent"])


def test_a_kaggle_run_past_its_timeout_is_stopped_and_counts_as_cut(world, monkeypatch):
    # A run stuck or hung on Kaggle spends weekly GPU hours until Kaggle stops it at 12 h. Past the job's own
    # timeout_h gpuq deletes the kernel, which takes the run with it, as the deadline does on Colab.
    set_queue(world, {"id": "k", "cmd": 'python -c "import time; time.sleep(60)"', "platform": "kaggle",
                      "timeout_h": 0.0003, "max_interruptions": 0})     # about one second, no second try
    d = make(world, monkeypatch)
    run_until(d, lambda r: statuses(r, "k") == ("failed",), timeout=60)
    k = d.state["jobs"]["k"]
    assert k["last_outcome"] == "interrupted" and k["attempts"] == 1 and d.state["lanes"]["kaggle"] is None
    book = json.loads((world["tmp"] / "fake" / "kaggle" / "book.json").read_text())
    assert "kernels delete" in book["calls"] and book["runs"] == 1 and "pid" not in book
    assert "past its timeout" in d.attempt_log("k", 1).read_text()


def test_a_kaggle_run_is_followed_when_kaggle_refuses_the_delete(world, monkeypatch):
    set_queue(world, {"id": "k", "cmd": 'python -c "import time; time.sleep(4)"', "platform": "kaggle",
                      "timeout_h": 0.0003})
    d = make(world, monkeypatch)
    real = d._kaggle
    d._kaggle = lambda *a, **kw: (1, "500 Internal Server Error") if a[:2] == ("kernels", "delete") else real(*a, **kw)
    run_until(d, lambda r: statuses(r, "k") == ("done",))
    told = [m for m in world["sent"] if "refused to delete" in m]
    assert len(told) == 1 and "kaggle.com/code/" in told[0]        # told once, and the run kept to its end


def test_a_run_kaggle_keeps_queued_is_never_pushed_again_and_cancelled_by_hand_goes_back(world, monkeypatch):
    # December 2026: Kaggle kept T4 runs QUEUED for days with the weekly quota untouched. The dispatcher took
    # QUEUED for running, cut each run at 13 h and pushed a new version next to it, six times over.
    monkeypatch.setenv("FAKE_KAGGLE_QUEUED", "-1")
    set_queue(world, {"id": "w", "cmd": "python job.py", "platform": "kaggle"},
              {"id": "c", "cmd": "python job.py", "gpu": "CPU", "platform": "kaggle"})
    d = make(world, monkeypatch, kaggle_max_run_s=0, kaggle_queued_notify_s=0)
    for _ in range(5):
        d.step()
    book = world["tmp"] / "fake" / "kaggle" / "book.json"
    assert d.state["lanes"]["kaggle"]["job"] == "w" and d.state["jobs"]["w"]["status"] == "running"
    assert json.loads(book.read_text())["runs"] == 1        # nothing pushed on top of the queued run
    told = [m for m in world["sent"] if "in Kaggle's queue" in m]
    assert len(told) == 1 and "kaggle.com/code/" in told[0]
    (world["tmp"] / "fake" / "kaggle" / "cancel").write_text("")   # Cancel run on the page
    d.kaggle_env.pop("FAKE_KAGGLE_QUEUED")
    d.t["kaggle_max_run_s"] = 13 * 3600                     # the CPU job below really runs
    run_until(d, lambda r: statuses(r, "c") == ("done",))
    w = d.state["jobs"]["w"]
    assert w["status"] == "pending" and not w.get("attempts")        # not the job's fault
    assert d.state["unavailable"]["kaggle"] > time.time() and d.state["rest_why"]["kaggle"] == "gpu"
    assert any(m.startswith("Kaggle gives no GPU") for m in world["sent"])


def test_a_kaggle_run_that_waits_in_the_queue_and_then_runs_is_followed_to_its_end(world, monkeypatch):
    monkeypatch.setenv("FAKE_KAGGLE_QUEUED", "3")
    set_queue(world, {"id": "s", "cmd": "python job.py", "platform": "kaggle"})
    d = make(world, monkeypatch)
    run_until(d, lambda r: statuses(r, "s") == ("done",))
    assert d.state["jobs"]["s"]["attempts"] == 1
    assert json.loads((world["tmp"] / "fake" / "kaggle" / "book.json").read_text())["runs"] == 1
    assert not any("in Kaggle's queue" in m for m in world["sent"])


def test_a_run_kaggle_keeps_queued_too_long_is_stopped_by_gpuq_and_goes_back(world, monkeypatch):
    # December 2026: Kaggle gave no machine for hours, to T4 and CPU runs alike, and a person had to find the
    # run on the page to cancel it. Now gpuq stops it itself after kaggle_queued_stop_s.
    monkeypatch.setenv("FAKE_KAGGLE_QUEUED", "-1")
    set_queue(world, {"id": "g", "cmd": "python job.py", "platform": "kaggle"})
    d = make(world, monkeypatch, kaggle_queued_only_stop_s=0)
    run_until(d, lambda r: statuses(r, "g") == ("pending",) and d.state["lanes"]["kaggle"] is None)
    g = d.state["jobs"]["g"]
    assert not g.get("attempts")                                    # not the job's fault
    assert d.state["rest_why"]["kaggle"] == "gpu" and d.state["unavailable"]["kaggle"] > time.time()
    book = json.loads((world["tmp"] / "fake" / "kaggle" / "book.json").read_text())
    assert "kernels delete" in book["calls"] and book["runs"] == 1 and "queued" not in book
    assert any(m.startswith("Kaggle gives no GPU") for m in world["sent"])


def test_a_job_only_kaggle_may_run_keeps_its_place_in_kaggles_queue(world, monkeypatch):
    # 15 December 2026: Kaggle kept every run, T4 and CPU, in its queue for more than an hour.
    # A job stopped at 60 min and pushed again later waited from zero each time.
    monkeypatch.setenv("FAKE_KAGGLE_QUEUED", "-1")
    set_queue(world, {"id": "k", "cmd": "python job.py", "gpu": "CPU", "platform": "kaggle"})
    d = make(world, monkeypatch, kaggle_queued_stop_s=0, kaggle_queued_notify_s=0)
    for _ in range(5):
        d.step()
    book = json.loads((world["tmp"] / "fake" / "kaggle" / "book.json").read_text())
    assert d.state["lanes"]["kaggle"]["job"] == "k" and "kernels delete" not in book["calls"]
    assert book["runs"] == 1 and not d.state.get("unavailable", {}).get("kaggle")
    told = [m for m in world["sent"] if "in Kaggle's queue" in m]
    assert len(told) == 1 and "leaves it in line" in told[0] and "1440 min" in told[0]


def test_only_a_job_no_other_lane_may_take_waits_in_kaggles_line(world, monkeypatch):
    s = world["settings"]
    s["colab"]["cpu_jobs"] = True
    d = make(world, monkeypatch, settings=s)
    job = lambda **k: {"id": "j", "platform": "auto", "gpu": "T4", **k}
    assert d._kaggle_only(job(platform="kaggle"))
    assert not d._kaggle_only(job())                       # an auto GPU job may go to Colab
    assert not d._kaggle_only(job(gpu="CPU"))              # Colab takes CPU jobs here
    s["colab"]["cpu_jobs"] = False
    assert d._kaggle_only(job(gpu="CPU"))                  # only Kaggle runs CPU jobs
    d.state["jobs"]["j"] = {"attempts": 1, "platform": "kaggle"}
    assert d._kaggle_only(job())                           # it ran on Kaggle once: it stays there


def test_a_cpu_run_kaggle_keeps_queued_rests_the_whole_kaggle_lane(world, monkeypatch):
    monkeypatch.setenv("FAKE_KAGGLE_QUEUED", "-1")
    set_queue(world, {"id": "c", "cmd": "python job.py", "gpu": "CPU", "platform": "kaggle"},
              {"id": "c2", "cmd": "python job.py", "gpu": "CPU", "platform": "kaggle"})
    d = make(world, monkeypatch, kaggle_queued_only_stop_s=0)
    run_until(d, lambda r: statuses(r, "c") == ("pending",) and d.state["lanes"]["kaggle"] is None)
    for _ in range(3):
        d.step()
    assert d.state["rest_why"]["kaggle"] == "lane" and d.state["lanes"]["kaggle"] is None   # c2 waits too
    assert json.loads((world["tmp"] / "fake" / "kaggle" / "book.json").read_text())["runs"] == 1
    assert any(m.startswith("Kaggle gives no machine") for m in world["sent"])


def test_cancel_a_running_kaggle_job_stops_it_on_kaggle(world, monkeypatch):
    set_queue(world, {"id": "long", "cmd": "python job.py --sleep 60", "platform": "kaggle"})
    d = make(world, monkeypatch)
    run_until(d, lambda r: statuses(r, "long") == ("running",))
    set_queue(world, {"id": "long", "cmd": "python job.py --sleep 60", "platform": "kaggle", "cancel": True})
    run_until(d, lambda r: statuses(r, "long") == ("cancelled",), timeout=60)
    book = json.loads((world["tmp"] / "fake" / "kaggle" / "book.json").read_text())
    assert "kernels delete" in book["calls"] and "pid" not in book and d.state["lanes"]["kaggle"] is None
    assert not any("cannot be stopped" in m or "refused" in m for m in world["sent"])


def test_kaggle_not_answering_the_status_is_told_once(world, monkeypatch):
    set_queue(world, {"id": "s", "cmd": "python job.py", "platform": "kaggle"})
    d = make(world, monkeypatch, kaggle_status_notify_s=0)
    real = d._kaggle

    def no_status(*args, **kw):
        return (1, "503 Service Unavailable") if args[:2] == ("kernels", "status") else real(*args, **kw)

    d._kaggle = no_status
    for _ in range(4):
        d.step()
    assert d.state["jobs"]["s"]["status"] == "running"      # a failed status still counts as running
    assert sum("has not answered the status of s" in m for m in world["sent"]) == 1
    d._kaggle = real
    run_until(d, lambda r: statuses(r, "s") == ("done",))
    assert sum("has not answered" in m for m in world["sent"]) == 1


def test_an_unreadable_queue_restarts_the_dispatcher_and_notifies(world, monkeypatch):
    d = make(world, monkeypatch, queue_restart_after_s=50, queue_notify_after_s=100)
    assert d.step() and "queue_down" not in d.state
    read = d.read_queue

    def broken():
        raise RuntimeError("Could not resolve host: github.com")

    d.read_queue = broken
    assert d.step() and d.state["queue_down"]["restarts"] == 0      # the first failure starts the clock
    d.state["queue_down"]["since"] -= 60
    assert not d.step()                                              # 60 s without the queue, restart
    assert d.step() and not world["sent"]                            # once per period, and no message yet
    d.state["queue_down"]["since"] -= 60
    d.state["lanes"]["colab"] = {"job": "x"}
    assert d.step()                                                  # never under a Colab attempt
    assert sum(m.startswith("gpuq cannot read the queue") for m in world["sent"]) == 1
    d.state["lanes"]["colab"] = None
    assert not d.step()                                              # 120 s, second period
    d2 = make(world, monkeypatch, queue_restart_after_s=50, queue_notify_after_s=100)
    assert d2.state["queue_down"]["restarts"] == 2 and d2.state["queue_down"]["notified"]   # survives the restart
    d2.read_queue = broken
    assert d2.step() and len(world["sent"]) == 1                     # one message per outage
    d2.read_queue = read
    assert d2.step() and "queue_down" not in d2.state
    assert world["sent"][-1].startswith("gpuq: The queue is readable again")


def test_cancel_a_running_colab_job_and_a_pending_one(world, monkeypatch):
    set_queue(world, {"id": "long", "cmd": "python job.py --sleep 20", "platform": "colab"},
              {"id": "later", "cmd": "python job.py", "platform": "colab"})
    d = make(world, monkeypatch)
    run_until(d, lambda r: (d.state["lanes"]["colab"] or {}).get("job") == "long" and
              "job running" in d.attempt_log("long", 1).read_text())
    set_queue(world, {"id": "long", "cmd": "python job.py --sleep 20", "platform": "colab", "cancel": True},
              {"id": "later", "cmd": "python job.py", "platform": "colab", "cancel": True})
    run_until(d, lambda r: statuses(r, "long", "later") == ("cancelled", "cancelled"))
    assert d.state["jobs"]["long"]["last_outcome"] == "cancelled" and "attempts" not in d.state["jobs"]["later"]


def test_a_restart_during_a_colab_attempt_counts_as_a_cut_and_the_job_is_relaunched(world, monkeypatch):
    set_queue(world, {"id": "r", "cmd": "python job.py --sleep 1", "platform": "colab"})
    d = make(world, monkeypatch)
    run_until(d, lambda r: (d.state["lanes"]["colab"] or {}).get("job") == "r")
    d.colab_thread.join(timeout=60)                      # let the old attempt end before "restarting"
    d2 = make(world, monkeypatch)                        # new process: same state file, no thread
    run_until(d2, lambda r: statuses(r, "r") == ("done",))
    assert d2.state["jobs"]["r"]["interruptions"] == 1 and d2.state["jobs"]["r"]["attempts"] == 2


def test_follow_gives_up_on_a_vm_that_stopped_answering(tmp_path):
    good = f"{vm.BEGIN}\n[t] one\n\n{vm.MARK} 8 running 9000 12000 70.5 35,1200\n"
    answers = iter([(0, good)] + [(1, "RuntimeError: Connection was lost.")] * 3)
    outcome, tail = D.follow(lambda off: next(answers), tmp_path / "a.log", sleep=lambda s: None, max_failures=3,
                             beat_s=0)
    assert outcome == "interrupted" and "[t] one" in tail and "the VM does not answer" in tail
    assert "RAM free 9000 of 12000 MB, disk free 70.5 GB, GPU util%,MiB 35,1200" in tail
    offsets = []
    answers = iter([(0, good), (1, "timeout"), (0, f"{vm.BEGIN}\n[t] two\n\n{vm.MARK} 16 exit 0 9000 12000 70.5 -\n")])
    outcome, tail = D.follow(lambda off: offsets.append(off) or next(answers), tmp_path / "b.log",
                             sleep=lambda s: None)
    assert outcome == "done" and offsets == [0, 8, 8] and "[t] two" in tail
    answers = iter([(0, good), (1, "[colab] Session 'gpuq' appears to be lost (404/401). Cleaning up.")])
    outcome, tail = D.follow(lambda off: next(answers), tmp_path / "c.log", sleep=lambda s: None, max_failures=6)
    assert outcome == "interrupted" and "poll failed 1/6" in tail      # a released VM is not polled five more times
    answers = iter([(0, good), (1, "[colab] Session 'gpuq' not found.\n")])
    outcome, tail = D.follow(lambda off: next(answers), tmp_path / "d.log", sleep=lambda s: None, max_failures=6)
    assert outcome == "interrupted" and "poll failed 1/6" in tail


def test_follow_keeps_a_live_vm_whose_poll_failed_on_the_network(tmp_path):
    # What the CLI printed on 2026-11-13 for a read timeout on a VM that was alive: the traceback shows library
    # source, and one of its lines says "Kernel not found at". That is one failed poll, not a released VM.
    traceback = ("╭───── Traceback (most recent call last) ─────╮\n"
                 "│   179 │   │   │   │   self.log.warning(\"Kernel not found at: %s\",  │\n"
                 "╰─────────────────────────────────────────────╯\n"
                 "ReadTimeout: HTTPSConnectionPool(host='8080-gpu-t4.prod.colab.dev', port=443): Read timed out.\n")
    good = f"{vm.BEGIN}\n[t] one\n\n{vm.MARK} 8 running 9000 12000 70.5 35,1200\n"
    end = f"{vm.BEGIN}\n[t] two\n\n{vm.MARK} 16 exit 0 9000 12000 70.5 -\n"
    answers = iter([(0, good), (1, traceback), (0, end)])
    outcome, tail = D.follow(lambda off: next(answers), tmp_path / "a.log", sleep=lambda s: None, max_failures=6)
    assert outcome == "done" and "poll failed 1/6" in tail and "[t] two" in tail
    assert "the VM does not answer" not in tail


def test_watchdog_cuts_a_silent_exec_and_spares_a_chatty_one(tmp_path):
    silent = [sys.executable, "-c", "print('hi', flush=True); import time; time.sleep(30)"]
    rc, tail = D.run_watched(silent, 60, tmp_path / "silent.log", silence_s=1.5, watch_s=0.2)
    assert rc != 0 and "hi" in tail and "no output for" in tail
    chatty = [sys.executable, "-c", "import time\nfor i in range(6):\n print(i, flush=True); time.sleep(0.5)\n"]
    rc, tail = D.run_watched(chatty, 60, tmp_path / "chatty.log", silence_s=1.5, watch_s=0.2)
    assert rc == 0 and "stopped the command" not in tail


def test_high_mem_is_asked_only_for_jobs_that_want_it(world, monkeypatch):
    set_queue(world, {"id": "hm", "cmd": "python job.py", "platform": "colab", "high_mem": True},
              {"id": "std", "cmd": "python job.py", "platform": "colab", "depends_on": ["hm"]})
    d = make(world, monkeypatch)
    run_until(d, lambda r: statuses(r, "hm", "std") == ("done", "done"))
    book = json.loads((world["tmp"] / "fake" / "colab.json").read_text())
    gpu_news = [a for a in book["new_args"] if "--gpu" in a]
    assert "--high-mem" in gpu_news[0] and "--high-mem" not in gpu_news[1]
