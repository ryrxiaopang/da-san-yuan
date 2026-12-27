"""Tests for tools/run_queue.py, with tiny fake jobs instead of real training."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.run_queue import Queue, fewer_workers, unhealthy  # noqa: E402


def run(folder, jobs):
    path = folder / "queue.jsonl"
    path.write_text("\n".join(json.dumps(j) for j in jobs))
    Queue(str(path), poll=0.1, pause=0.1).run(wait_for_more=False)
    return (folder / "queue.log").read_text()


def script(folder, name, code):
    (folder / name).write_text(code)
    return str(folder / name)


def test_a_crashed_job_is_started_again_and_then_the_next_one_runs(tmp_path):
    # Crashes the first time, works the second time (it finds the save it left behind).
    crash = script(tmp_path, "crash.py", """
import os, sys
if not os.path.exists("save"):
    open("save", "w").close(); sys.exit("out of memory")
open("model.pt", "w").write(sys.argv[2])
""")
    jobs = [{"name": "a", "cmd": ["python", crash, "--workers", "14"], "done": "model.pt", "cwd": str(tmp_path)},
            {"name": "b", "cmd": ["python", "-c", "print('chips per hand')"], "done_text": "chips per hand"}]
    log = run(tmp_path, jobs)
    assert (tmp_path / "model.pt").read_text() == "12"            # 2 fewer workers after the crash
    assert log.count("started a") == 2 and "finished a" in log and "finished b" in log
    assert "started" not in run(tmp_path, jobs)[len(log):]        # finished jobs are not run again


def test_an_unhealthy_run_is_stopped_and_its_tests_are_skipped(tmp_path):
    bad = script(tmp_path, "bad.py", """
import json, time
open("bad.jsonl", "w").write(json.dumps({"iteration": 100, "chips": -0.5, "low": -0.9, "high": -0.1}) + "\\n")
time.sleep(60)
""")
    log = run(tmp_path, [
        {"name": "bad", "cmd": ["python", bad], "done": "bad.pt", "history": "bad.jsonl", "floor": 0.4,
         "cwd": str(tmp_path)},
        {"name": "test_bad", "cmd": ["python", "-c", "0"], "needs": "bad.pt", "done_text": "x", "cwd": str(tmp_path)},
        {"name": "next", "cmd": ["python", "-c", "print('ok')"], "done_text": "ok"}])
    assert "worse than the bot it started from" in (tmp_path / "bad.stopped").read_text()
    assert "started test_bad" not in log and "finished next" in log


def test_a_hung_job_and_a_job_that_always_fails_do_not_block_the_queue(tmp_path):
    log = run(tmp_path, [
        {"name": "hang", "cmd": ["python", "-c", "import time; time.sleep(60)"], "done_text": "x", "quiet": 0.005},
        {"name": "next", "cmd": ["python", "-c", "print('ok')"], "done_text": "ok"}])
    assert log.count("hang hung") == 5 and "STOPPED hang" in log and "finished next" in log


def test_health_checks():
    good = [{"iteration": 1, "kl": 0.1, "entropy": 0.2}, {"iteration": 100, "chips": 0.3, "low": -0.1, "high": 0.7}]
    assert unhealthy(good, floor=0.43) is None                    # below the floor, but it could be luck
    assert "not a number" in unhealthy([{"iteration": 5, "kl": float("nan")}])
    assert "drifted" in unhealthy([{"iteration": 5, "kl": 1.5}])
    assert "stopped trying" in unhealthy([{"iteration": 5, "entropy": 0.001}])


def test_workers_never_drop_below_the_minimum():
    assert fewer_workers(["x", "--workers", "14"], 2) == ["x", "--workers", "10"]
    assert fewer_workers(["x", "--workers", "14"], 9) == ["x", "--workers", "6"]
    assert fewer_workers(["x", "--workers", "4"], 1) == ["x", "--workers", "4"]
    assert fewer_workers(["x"], 3) == ["x"]
