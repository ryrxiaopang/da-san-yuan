"""
A page in your browser that shows, while training runs, how the bot learns and how it plays.

    double-click live_view.bat            (or: python tools/live_view.py)

Then open http://localhost:8123. The page has two parts:

    learning   charts from the training run's learning curve (runs/NAME.jsonl): score against the
               other bots, how much it changed from the bot it started from, how sure it is
    playing    a mahjong table where the newest saved bot plays practice hands (tools/live_table.py)

It only READS training files and never changes them. It is one small process without the GPU, at the
lowest priority, and it only plays a hand when a page asks for one. So it can stay open during training.

By default it looks in the `runs` folder of every project folder next to this one, because the pong/kong
training runs in a folder of its own. Choose other folders with --runs.
"""

import argparse
import json
import math
import os
import re
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")         # one maths thread: saves about 0.5 GB of memory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PORT = 8123
PAGE = Path(__file__).with_name("live_view.html")
# What ml/train_ppo.py uses when an option isn't given.
DEFAULTS = {"iterations": 300, "temperature": 5.0, "check_vs": "greedy", "resume_every": 10, "kl_weight": 0.02}
STILL_NEWS = 300           # seconds: a run that wrote something this recently counts as running


# --------------------------------------------------------------------------
# Reading small text files that another program is writing
# --------------------------------------------------------------------------
_cache = {}


def read_cached(path, parse):
    """parse(text) of a file, done again only when the file has changed. None if it can't be read."""
    try:
        stat = os.stat(path)
        stamp = (stat.st_mtime_ns, stat.st_size)
        key = (str(path), parse)
        if key not in _cache or _cache[key][0] != stamp:
            _cache[key] = (stamp, parse(Path(path).read_text(encoding="utf-8", errors="replace")))
        return _cache[key][1]
    except OSError:
        return None


def json_lines(text):
    """One record per line. A half-written last line is ignored."""
    records = []
    for line in text.splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return [r for r in records if isinstance(r, dict)]


def options_of(cmd):
    """["ml/train_ppo.py", "--init", "a.pt", "--resume"] -> {"init": "a.pt", "resume": True}"""
    options = {}
    for i, word in enumerate(cmd):
        if word.startswith("--"):
            has_value = i + 1 < len(cmd) and not cmd[i + 1].startswith("--")
            options[word[2:].replace("-", "_")] = cmd[i + 1] if has_value else True
    return options


# --------------------------------------------------------------------------
# One training run
# --------------------------------------------------------------------------
class Run:
    """A learning curve (NAME.jsonl) and everything saved next to it."""

    def __init__(self, history, base, bases=None):
        self.history = Path(history)
        self.name = self.history.stem
        self.folder = self.history.parent                   # where its saves are
        self.base = Path(base)                              # the runs folder it was found in
        self.bases = [Path(b) for b in bases or [base]]     # its queue and test matches can be in another one
        self.id = f"{self.base.parent.name}/{self.history.relative_to(self.base).with_suffix('').as_posix()}"

    def records(self):
        return read_cached(self.history, json_lines) or []

    def rounds(self):
        return [r for r in self.records() if "entropy" in r]

    def checks(self):
        return [r for r in self.records() if "chips" in r]

    def last_round(self):
        rounds = self.rounds()
        return rounds[-1]["iteration"] if rounds else 0

    def updated(self):
        try:
            return self.history.stat().st_mtime
        except OSError:
            return 0.0

    def queue_job(self):
        """This run's line in a training queue (tools/run_queue.py), if it has one."""
        for base in self.bases:
            for job in queue_jobs(base):
                out = options_of(job["cmd"]).get("out")
                if out and same_file(job_folder(job, base) / out, self.history.with_suffix(".pt")):
                    return dict(job, cwd=str(job_folder(job, base)))
        return None

    def settings(self):
        """How it was started. "known" says whether that was found, or only partly guessed."""
        job = self.queue_job()
        if job:
            found = options_of(job["cmd"])
            place, floor = Path(job["cwd"]), job.get("floor")
        else:                                               # not from the queue: the first line of its log says a bit
            log = read_cached(self.history.with_suffix(".log"), str) or ""
            start = re.search(r"from (\S+\.pt) on \w+:.* temperature ([\d.]+)", log)
            versus = re.search(r"chips per hand vs (.+?) \(95%", log)
            found = {"init": start[1], "temperature": start[2]} if start else {}
            if versus:
                found["check_vs"] = versus[1]
            place, floor = self.base.parent, None
        settings = {**DEFAULTS, **{k: found[k] for k in found if k in DEFAULTS}}
        for name in ("iterations", "resume_every"):
            settings[name] = int(settings[name])
        for name in ("temperature", "kl_weight"):
            settings[name] = float(settings[name])
        settings["iterations"] = max(settings["iterations"], self.last_round())
        settings["init"] = str(place / found["init"]) if "init" in found else None
        settings.update(known=job is not None, floor=floor, versus_known=job is not None or "check_vs" in found)
        return settings

    def finished(self):
        """Is the finished bot there? (One that is older than the learning curve is from an earlier try.)"""
        try:
            return self.history.with_suffix(".pt").stat().st_mtime >= self.updated() - 1
        except OSError:
            return False

    def running(self):
        return not self.finished() and time.time() - self.updated() < STILL_NEWS

    def final_tests(self):
        """Finished tools/evaluate.py matches of this run's final bot (the trustworthy scores)."""
        tests = []
        for base in self.bases:
            folders = {job.get("name"): job_folder(job, base) for job in queue_jobs(base)}
            for log in sorted(base.glob("*.log")):
                test = read_cached(log, parse_match)
                if test and same_file(folders.get(log.stem, base.parent) / test["model"], self.history.with_suffix(".pt")):
                    tests.append(test)
        return tests


def job_folder(job, base):
    """The folder a queue job runs in."""
    return Path(job.get("cwd") or Path(base).parent)


def same_file(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def parse_match(text):
    """The result printed by tools/evaluate.py, or None if this log is something else (or not finished)."""
    # "net (runs/a.pt) vs ..." or "net:runs/a.pt vs ..."
    head = re.search(r"^net(?: \(|:)(\S+?\.pt)\)? vs (?:3x )?(\S+): ([\d,]+) deals", text, re.M)
    score = re.search(r"chips per hand vs .*: ([+-][\d.]+)\s+95% CI ([+-][\d.]+) to ([+-][\d.]+)", text)
    if not head or not score:
        return None
    return {"model": head[1], "vs": plain_name(head[2]), "deals": int(head[3].replace(",", "")),
            "chips": float(score[1]), "low": float(score[2]), "high": float(score[3])}


def plain_name(vs):
    """"net:runs/bppo_s0.pt" -> "bppo_s0"; other names stay as they are. "net-rule:..." is a network that plays with a
    fixed rule for its pongs, kongs or chows: that stays visible."""
    names = []
    for name in vs.split(","):
        kind, _, file = name.partition(":")
        names.append(name if not file else Path(file).stem + ("" if kind == "net" else f" ({kind[4:]})"))
    return ", ".join(names)


def queue_jobs(base):
    """The jobs in all queue files of a runs folder."""
    jobs = []
    for path in sorted(Path(base).glob("*queue*.jsonl")):
        jobs += [job for job in read_cached(path, json_lines) or [] if isinstance(job.get("cmd"), list)]
    return jobs


def find_runs(bases):
    """Every training run, the one to watch first: running ones, then finished ones, then short tries."""
    runs = []
    for base in bases:
        for path in Path(base).rglob("*.jsonl"):
            if "queue" not in path.name:
                run = Run(path, base, bases)
                rounds = run.rounds()
                # Tries of a few rounds are only listed while they run.
                if rounds and "changed" in rounds[-1] and (len(rounds) >= 5 or run.running()):
                    runs.append(run)
    runs.sort(key=lambda r: (r.running(), r.last_round() >= 20, r.updated()), reverse=True)
    return runs


# --------------------------------------------------------------------------
# What the page asks for
# --------------------------------------------------------------------------
def what_runs_now(bases, runs):
    """One sentence about what is going on. A training run can also have been started outside the queue."""
    now = queue_news(bases)
    outside = [r.name for r in runs if r.running() and r.name not in now["text"]]
    if outside:
        now = {"text": f"Training {' and '.join(outside)} now." + (f" {now['text']}" if now["busy"] else ""), "busy": True}
    return now


def queue_news(bases):
    """What the training queue is doing."""
    news = [(p.stat().st_mtime, p) for p in (Path(b) / "queue_status.txt" for b in bases) if p.exists()]
    if not news:
        return {"text": "No training queue found.", "busy": False}
    updated, path = max(news)
    line = (read_cached(path, str) or "").strip()
    said = line.split("  ", 1)[-1]                          # without the time in front
    job_name = re.match(r"running ([^,\s]+)", said)
    if not job_name:
        return {"text": "Nothing is running: " + said + ".", "busy": False}
    if time.time() - updated > STILL_NEWS:                  # the queue writes this file every 20 seconds
        return {"text": f"The training queue has stopped. Its last job was {job_name[1]}.", "busy": False}
    job = next((j for j in queue_jobs(path.parent) if j.get("name") == job_name[1]), None)
    options = options_of(job["cmd"]) if job else {}
    script = " ".join(job["cmd"][:2]) if job else ""
    if "train_ppo" in script or "train_reinforce" in script:
        return {"text": f"Training {job_name[1]} now.", "busy": True}
    if "evaluate" in script:
        bot = options.get("bot", "net")
        name = plain_name(bot) if ":" in bot else Path(options.get("model", bot)).stem
        return {"text": f"Test match now: {name} against {plain_name(options.get('vs', 'greedy'))}, "
                        f"{int(options.get('deals', 1000)):,} deals.", "busy": True}
    return {"text": f"Running {job_name[1]} now.", "busy": True}


def run_report(run):
    """Everything the charts need about one run."""
    settings, rounds = run.settings(), run.rounds()
    recent = sorted(r["seconds"] for r in rounds[-20:] if "seconds" in r)
    return {
        "id": run.id, "name": run.name, "running": run.running(), "finished": run.finished(),
        "round": run.last_round(), "rounds": settings["iterations"], "rounds_known": settings["known"],
        "seconds": recent[len(recent) // 2] if recent else None,          # a typical round
        "quiet_for": time.time() - run.updated(),
        "vs": plain_name(settings["check_vs"]) if settings["versus_known"] else None,
        "floor": settings["floor"], "start": Path(settings["init"]).stem if settings["init"] else None,
        "curve": [[r["iteration"], r.get("changed"), r.get("entropy")] for r in rounds],
        "checks": [{k: r.get(k) for k in ("iteration", "chips", "low", "high", "win_rate", "deal_in_rate")}
                   for r in run.checks()],
        "tests": run.final_tests(),
    }


def state(bases, run_id=None, compare_id=None):
    runs = find_runs(bases)
    by_id = {r.id: r for r in runs}
    chosen = by_id.get(run_id) or (runs[0] if runs else None)
    return {
        "now": what_runs_now(bases, runs),
        "runs": [{"id": r.id, "name": r.name, "folder": r.id.rsplit("/", 1)[0], "running": r.running(),
                  "round": r.last_round()} for r in runs],
        "run": run_report(chosen) if chosen else None,
        "compare": run_report(by_id[compare_id]) if compare_id in by_id else None,
    }


def without_nan(value):
    """JSON in the browser has no "not a number" or infinity, so those become empty."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: without_nan(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [without_nan(v) for v in value]
    return value


class Handler(BaseHTTPRequestHandler):
    bases = []
    table = None                       # the mahjong table, made at the first hand (loading PyTorch takes a while)
    table_lock = threading.Lock()      # one hand at a time

    def do_GET(self):
        url = urlparse(self.path)
        ask = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                return self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/state":
                return self.reply_json(state(self.bases, ask.get("run"), ask.get("compare")))
            if url.path == "/api/hand":
                return self.reply_json(self.hand(ask))
        except (ConnectionError, TimeoutError):
            return                                          # the page was closed while we were answering
        except Exception as error:                          # show the problem on the page and keep going
            return self.reply_json({"error": f"{type(error).__name__}: {error}"}, 500)
        self.reply_json({"error": "no such page"}, 404)

    def hand(self, ask):
        run = next((r for r in find_runs(self.bases) if r.id == ask.get("run")), None)
        if run is None:
            return {"error": "this training run is gone"}
        with Handler.table_lock:
            if Handler.table is None:
                from tools.live_table import Table
                Handler.table = Table()
            return Handler.table.play(run, int(ask.get("number", 0)), ask.get("vs", "balanced"))

    def reply_json(self, data, code=200):
        self.reply(json.dumps(without_nan(data)).encode(), "application/json", code)

    def reply(self, body, kind, code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass                                                # don't print every request


class Server(ThreadingHTTPServer):
    allow_reuse_address = False        # on Windows, True would let two displays share one address
    daemon_threads = True


def lowest_priority():
    """Training always goes first."""
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x40)          # 0x40 = idle
    else:
        os.nice(19)


def main():
    ap = argparse.ArgumentParser(description="Live view of the training (see the top of this file)")
    ap.add_argument("--runs", nargs="*", help="runs folders to look in (default: those of all project folders next to this one)")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true", help="don't open the page")
    args = ap.parse_args()
    address = f"http://localhost:{args.port}"
    try:
        server = Server(("127.0.0.1", args.port), Handler)               # 127.0.0.1: only this PC can open it
    except OSError:
        print(f"The display is already running (or something else uses port {args.port}): {address}")
        if not args.no_browser:
            webbrowser.open(address)
        return
    lowest_priority()
    Handler.bases = args.runs or sorted(str(p) for p in Path(__file__).resolve().parents[2].glob("*/runs"))
    print(f"Live view: {address}\nReading: {', '.join(Handler.bases)}\nClose this window to stop it.", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    server.serve_forever()


if __name__ == "__main__":
    main()
