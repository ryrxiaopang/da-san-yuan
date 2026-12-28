"""Runs a list of long jobs one after another, unattended (for example overnight).

    python tools/run_queue.py runs/queue.jsonl

- The next job starts by itself as soon as the one before it finishes.
- A job that crashes, or hangs, is started again. Training jobs use --resume, so they carry
  on from their last save. Each restart uses 2 fewer workers, in case memory was the problem.
- A training run that goes wrong (see `unhealthy`) is stopped, the reason is written to
  runs/NAME.stopped, and the next job starts.
- Finished jobs are skipped, so this can be stopped and started at any time.
- New lines can be added to the queue file while it runs. When everything is done, it waits
  for new lines.

The queue file has one job per line, in JSON:
  name      short name, also used for runs/NAME.log and runs/NAME.stopped
  cmd       what to run, as a list (the first word "python" = the Python running this file)
  done      a file that exists once the job is finished, or
  done_text words that are in the job's log once it is finished
  needs     (optional) a file the job can't start without; the job is skipped if it's missing
  history   (optional) the .jsonl learning curve of a training run, for the health checks
  floor     (optional) chips per hand the bot started from (see `unhealthy`)
  quiet     (optional) minutes without any news before the job counts as hung (default 30)
  cwd       (optional) folder to run in
What it is doing right now is in runs/queue_status.txt, and everything it did in runs/queue.log.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

MAX_CRASHES = 5            # in a row, without any progress in between
FEWEST_WORKERS = 6
WINDOWS = os.name == "nt"


def read_queue(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_history(path):
    """The learning curve so far. A half-written last line is ignored."""
    records = []
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def unhealthy(records, floor=None):
    """Why this training run should be stopped, or None if it looks fine."""
    for r in records:
        where = f"at round {r.get('iteration')}"
        if any(isinstance(v, float) and not math.isfinite(v) for v in r.values()):
            return f"a number became infinite or 'not a number' {where}"
        if r.get("kl", 0) > 1.0:
            return f"the network drifted too far from its starting point (KL {r['kl']:.2f}) {where}"
        if r.get("entropy", 1) < 0.02:
            return f"the network stopped trying different discards (entropy {r['entropy']:.3f}) {where}"
        # Even the top of the 95% confidence interval is below where the bot started.
        if floor is not None and "chips" in r and r["high"] < floor:
            return f"it got worse than the bot it started from ({r['chips']:+.3f}, started at {floor:+.3f}) {where}"
    return None


def fewer_workers(cmd, crashes):
    """The same command with 2 fewer workers for every crash so far."""
    cmd = list(cmd)
    if "--workers" in cmd:
        i = cmd.index("--workers") + 1
        cmd[i] = str(max(min(FEWEST_WORKERS, int(cmd[i])), int(cmd[i]) - 2 * crashes))
    return cmd


def stop_tree(pid):
    """Stop a job that this program started, together with its worker processes."""
    if WINDOWS:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        subprocess.run(["pkill", "-KILL", "-P", str(pid)], capture_output=True)
        subprocess.run(["kill", "-KILL", str(pid)], capture_output=True)


class Queue:
    def __init__(self, path, poll=20.0, pause=60.0):
        self.path, self.poll, self.pause = path, poll, pause
        self.folder = os.path.dirname(os.path.abspath(path))

    def file(self, name):
        return os.path.join(self.folder, name)

    def say(self, text):
        with open(self.file("queue.log"), "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%d %b %H:%M')}  {text}\n")

    def status(self, text):
        with open(self.file("queue_status.txt"), "w", encoding="utf-8") as f:
            f.write(f"{time.strftime('%d %b %H:%M')}  {text}\n")

    def log_path(self, job):
        return self.file(job["name"] + ".log")

    def finished(self, job):
        if "done" in job:
            return os.path.exists(os.path.join(job.get("cwd", "."), job["done"]))
        if not os.path.exists(self.log_path(job)):
            return False
        with open(self.log_path(job), encoding="utf-8", errors="replace") as f:
            return job["done_text"] in f.read()

    def over(self, job):
        return self.finished(job) or os.path.exists(self.file(job["name"] + ".stopped"))

    def give_up(self, job, reason):
        with open(self.file(job["name"] + ".stopped"), "w", encoding="utf-8") as f:
            f.write(reason + "\n")
        self.say(f"STOPPED {job['name']}: {reason}")

    def run_once(self, job, crashes):
        """Start the job and watch it. Returns "ended", "hung" or the reason it is unhealthy."""
        cmd = fewer_workers(job["cmd"], crashes)
        if cmd[0] == "python":
            cmd[0] = sys.executable
        history = job.get("history") and os.path.join(job.get("cwd", "."), job["history"])
        # One maths thread per process saves about 0.5 GB of memory in every worker.
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        # Below-normal priority: whoever is using the PC goes first.
        flags = (subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW) if WINDOWS else 0
        with open(self.log_path(job), "a", encoding="utf-8") as log:
            process = subprocess.Popen(cmd, cwd=job.get("cwd"), env=env, stdout=log, stderr=log,
                                       stdin=subprocess.DEVNULL, creationflags=flags)
        self.say(f"started {job['name']} (process {process.pid}): {' '.join(cmd[1:])}")
        quiet, last_news = 0.0, None                       # quiet = seconds without news
        while process.poll() is None:
            time.sleep(self.poll)
            news = [os.path.getmtime(p) for p in (self.log_path(job), history) if p and os.path.exists(p)]
            quiet = quiet + self.poll if news == last_news else 0.0
            last_news = news
            records = read_history(history)
            at = f", round {records[-1]['iteration']}" if records else ""
            self.status(f"running {job['name']}{at}")
            reason = unhealthy(records, job.get("floor"))
            if reason:
                stop_tree(process.pid)
                return reason
            if quiet > 60 * job.get("quiet", 30):
                stop_tree(process.pid)
                return "hung"
        return "ended"

    def run_job(self, job):
        if job.get("needs") and not os.path.exists(os.path.join(job.get("cwd", "."), job["needs"])):
            return self.give_up(job, f"{job['needs']} is missing, so there was nothing to run it on")
        history = job.get("history") and os.path.join(job.get("cwd", "."), job["history"])
        crashes = in_a_row = 0
        while not self.finished(job):
            before = len(read_history(history))
            result = self.run_once(job, crashes)
            if self.finished(job):
                break
            if result not in ("ended", "hung"):
                return self.give_up(job, result)
            crashes += 1
            in_a_row = 1 if len(read_history(history)) > before + 10 else in_a_row + 1
            self.say(f"{job['name']} {'hung' if result == 'hung' else 'crashed'} (number {crashes})")
            if in_a_row >= MAX_CRASHES:
                return self.give_up(job, f"it failed {MAX_CRASHES} times in a row, see its log")
            time.sleep(self.pause)
        self.say(f"finished {job['name']}")

    def run(self, wait_for_more=True):
        said_empty = False
        while True:
            waiting = [job for job in read_queue(self.path) if not self.over(job)]
            if waiting:
                said_empty = False
                self.run_job(waiting[0])
                continue
            if not said_empty:
                self.say("the queue is empty")
                self.status("the queue is empty")
                said_empty = True
            if not wait_for_more:
                return
            time.sleep(self.poll)


def only_one(path):
    """Two of these at once would run every job twice, so the second one refuses to start."""
    lock = open(path, "a+")
    lock.seek(0)
    try:
        if WINDOWS:
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("run_queue.py is already running for this folder")
    return lock


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("queue", help="the queue file, one job per line")
    ap.add_argument("--no-wait", action="store_true", help="stop when the queue is empty")
    args = ap.parse_args()
    queue = Queue(args.queue)
    lock = only_one(queue.file("queue.lock"))              # held until this program ends
    queue.run(wait_for_more=not args.no_wait)
    lock.close()


if __name__ == "__main__":
    main()
