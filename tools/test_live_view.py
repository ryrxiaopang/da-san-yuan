"""Tests for the live view: python -m pytest tools/test_live_view.py -q"""

import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bots.network_bot import NetworkBot                    # noqa: E402
from ml.encode import NUM_PLANES                           # noqa: E402
from ml.model import build_model                           # noqa: E402
from tools import live_table, live_view                    # noqa: E402
from tools.evaluate import make_bot                        # noqa: E402

SMALL = {"channels": 8, "blocks": 1}


def save_network(path, seed, claim_head=False, **extra):
    torch.manual_seed(seed)
    model = build_model("suitgrid", NUM_PLANES, claim_head=claim_head, **SMALL)
    torch.save({"state_dict": model.state_dict(), "num_planes": NUM_PLANES, "model_type": "suitgrid", "size": SMALL,
                "value_head": False, "claim_head": claim_head, **extra}, path)
    return model


def make_run(tmp_path, rounds, name="try", resume_round=None, checks=()):
    """A training folder as ml/train_ppo.py and tools/run_queue.py leave it. Returns the Run."""
    runs = tmp_path / "project" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    save_network(runs / "start.pt", 0)
    job = {"name": name, "cwd": str(runs.parent), "floor": 0.4, "cmd": [
        "python", "ml/train_ppo.py", "--resume", "--init", "runs/start.pt", "--iterations", "300", "--kl-weight", "0.005",
        "--check-vs", "net:runs/start.pt", "--out", f"runs/{name}.pt"]}
    (runs / "queue.jsonl").write_text(json.dumps(job) + "\n")
    lines = []
    for i in range(1, rounds + 1):
        lines.append({"iteration": i, "seconds": 12.0, "entropy": 0.3, "changed": i / 1000, "kl": 0.01})
        if i in checks:
            lines.append({"iteration": i, "chips": 0.5, "low": 0.1, "high": 0.9, "win_rate": 0.25, "deal_in_rate": 0.17})
    (runs / f"{name}.jsonl").write_text("\n".join(map(json.dumps, lines)) + '\n{"iteration": 99')      # half a line
    if resume_round:
        model = save_network(runs / "unused.pt", resume_round)
        torch.save({"iteration": resume_round, "model": model.state_dict()}, runs / f"{name}_resume.pt")
    return live_view.Run(runs / f"{name}.jsonl", runs)


# ------------------------------------------------------------------ reading the training files
def test_settings_come_from_the_queue(tmp_path):
    run = make_run(tmp_path, 25)
    s = run.settings()
    assert (s["iterations"], s["kl_weight"], s["temperature"], s["floor"], s["known"]) == (300, 0.005, 5.0, 0.4, True)
    assert os.path.exists(s["init"])
    assert run.id == "project/try" and run.last_round() == 25


def test_settings_without_a_queue_come_from_the_log(tmp_path):
    run = make_run(tmp_path, 5)
    (run.base / "queue.jsonl").unlink()
    (run.base / "try.log").write_text("PPO from runs/start.pt on cuda: 256 deals x 8 plays per iteration, baseline critic, "
                                      "temperature 3.0, lr 5e-05, up to 3 epochs, seed 13\n")
    s = run.settings()
    assert s["temperature"] == 3.0 and os.path.exists(s["init"]) and not s["known"]


def test_final_match_is_read_from_its_log(tmp_path):
    run = make_run(tmp_path, 5)
    text = ("net (runs/try.pt) vs 3x net:runs/start.pt: 10,000 deals x 4 seats = 40,000 hands in 634s\n\n"
            "  chips per hand vs net:runs/start.pt: +0.691   95% CI +0.512 to -0.870\n")
    (run.base / "dup_try.log").write_text(text)
    (run.base / "dup_other.log").write_text(text.replace("try.pt", "retry.pt"))
    (run.base / "dup_busy.log").write_text("")
    assert run.final_tests() == [{"model": "runs/try.pt", "vs": "start", "deals": 10000, "chips": 0.691, "low": 0.512, "high": -0.87}]


def test_queue_in_another_folder(tmp_path):
    """The pong/kong runs: their learning curve is in one project folder, the queue and match logs in another."""
    run = make_run(tmp_path, 113, resume_round=110)
    other = tmp_path / "main" / "runs"
    other.mkdir(parents=True)
    job = json.loads((run.base / "queue.jsonl").read_text())
    match = {"name": "dup_try", "cwd": job["cwd"], "cmd": ["python", "tools/evaluate.py", "--bot", "net:runs/try.pt"]}
    (run.base / "queue.jsonl").unlink()
    (other / "queue.jsonl").write_text(json.dumps(job) + "\n" + json.dumps(match) + "\n")
    text = ("net:runs/try.pt vs 3x net-rule:runs/try.pt: 100,000 deals x 4 seats = 400,000 hands in 60s\n\n"
            "  chips per hand vs net-rule:runs/try.pt: +0.100   95% CI +0.050 to +0.150\n")
    (other / "dup_try.log").write_text(text)
    (other / "own.log").write_text(text)                         # a bot with the same name in the other folder

    found = live_view.find_runs([str(other), str(run.base)])[0]
    s = found.settings()
    assert s["known"] and s["floor"] == 0.4 and os.path.exists(s["init"])
    assert [t["vs"] for t in found.final_tests()] == ["try (rule)"]
    assert live_table.newest_save(found)[0] == 110


def test_state_of_the_page(tmp_path):
    run = make_run(tmp_path, 120, checks=(100,))
    make_run(tmp_path, 3, name="tiny")
    make_run(tmp_path, 120, checks=(100,))                       # the queue file with this run's line again
    (run.base / "queue_status.txt").write_text("29 Dec 00:13  running try, round 120\n")
    s = live_view.state([str(run.base)])
    assert s["now"] == {"text": "Training tiny now. Training try now.", "busy": True}       # tiny was started by hand
    (run.base / "queue_status.txt").write_text("29 Dec 00:13  the queue is empty\n")
    assert live_view.state([str(run.base)])["now"]["text"] == "Training try and tiny now."
    assert s["run"]["name"] == "try" and s["run"]["round"] == 120 and s["run"]["running"]
    assert s["run"]["vs"] == "start" and s["run"]["start"] == "start" and len(s["run"]["checks"]) == 1
    assert live_view.state([str(run.base)], "project/tiny", "project/try")["compare"]["name"] == "try"
    json.dumps(live_view.without_nan(s), allow_nan=False)


def test_not_a_number_becomes_empty():
    assert live_view.without_nan({"a": [float("nan"), 1.0], "b": float("inf")}) == {"a": [None, 1.0], "b": None}


# ------------------------------------------------------------------ never in the way of the training
def test_the_resume_file_is_never_read_near_a_save():
    readable = [r for r in range(1, 301) if live_table.safe_to_read(r, 10, 300)]
    assert readable
    for r in readable:
        next_save = min(n for n in [*range(10, 301, 10)] if n > r)
        assert next_save - r >= 5                                # at least five more rounds
        assert r % 10 != 0                                       # round 100 is noted before its save is written


def test_newest_save(tmp_path):
    run = make_run(tmp_path, 7)
    round_, file = live_table.newest_save(run)
    assert round_ == 0 and str(file).endswith("start.pt")        # nothing saved yet: the starting bot

    run = make_run(tmp_path, 113, resume_round=110, checks=(100,))
    save_network(run.folder / "try_100.pt", 100)
    save_network(run.folder / "try_200.pt", 200)                 # left over from an earlier try
    round_, file = live_table.newest_save(run)
    assert round_ == 110
    weights = NetworkBot(file).model.state_dict()
    saved = torch.load(run.folder / "try_resume.pt")["model"]
    assert all(torch.equal(weights[k], saved[k]) for k in saved)
    assert live_table.newest_save(run, have=110) == (110, None)  # nothing newer

    run = make_run(tmp_path, 119, resume_round=110)              # too close to the save of round 120
    assert live_table.newest_save(run)[0] == 100
    assert live_table.newest_save(run, have=110) == (110, None)

    (run.base / "queue.jsonl").unlink()                          # not known how often it saves: hands off
    run = live_view.Run(run.history, run.base)
    (run.base / "try.jsonl").write_text((run.base / "try.jsonl").read_text().split('{"iteration": 114')[0])
    assert live_table.newest_save(run)[0] == 100


def test_finished_run_uses_the_final_bot(tmp_path):
    run = make_run(tmp_path, 300)
    assert not run.finished()
    save_network(run.folder / "try.pt", 5)
    assert run.finished() and not run.running()
    assert live_table.newest_save(run) == (300, run.folder / "try.pt")
    old = time.time() - 3600
    os.utime(run.folder / "try.pt", (old, old))                  # older than the learning curve: an earlier try
    assert not run.finished()


# ------------------------------------------------------------------ the table
def test_watched_bot_plays_exactly_like_the_real_one(tmp_path):
    for claim_head in (False, True):
        save_network(tmp_path / "net.pt", 3, claim_head=claim_head)
        save_network(tmp_path / "start.pt", 4, claim_head=claim_head)
        for number in range(4):
            tables = []
            for bot in (NetworkBot(tmp_path / "net.pt"),
                        live_table.WatchedBot(tmp_path / "net.pt", NetworkBot(tmp_path / "start.pt"))):
                hand = live_table.play_hand(number, [bot, *[make_bot("greedy", None) for _ in range(3)]])
                tables.append([s["did"] for s in hand["steps"] if s["did"]])
            assert tables[0] == tables[1]


def test_steps_of_a_hand(tmp_path):
    save_network(tmp_path / "net.pt", 3)
    bot = live_table.WatchedBot(tmp_path / "net.pt", NetworkBot(tmp_path / "net.pt"))
    hand = live_table.play_hand(6, [bot, *[make_bot("greedy", None) for _ in range(3)]])
    assert hand["dealer"] == 2 and hand["wind"] == 1 and sum(hand["result"]["chips"]) == 0
    thinking = [s for s in hand["steps"] if s.get("thoughts")]
    assert thinking
    for step in thinking:
        thought = step["thoughts"][-1]
        shares = [share for _, share, _ in thought["options"]]
        assert abs(sum(shares) - 1) < 0.01 and shares == sorted(shares, reverse=True)
        assert thought["pick"] == thought["start_pick"]          # it is compared with itself here
        assert thought["pick"] in step["players"][0]["hand"]
    for step in hand["steps"]:                                   # no tile gets lost: 148 in all
        shown = sum(len(p["hand"]) + len(p["bonus"]) + len(p["discards"]) + sum(len(m) for _, m in p["melds"])
                    for p in step["players"])
        assert step["wall"] + shown == 148
    json.dumps(hand)


def test_table_plays_and_keeps_the_bot(tmp_path):
    run = make_run(tmp_path, 113, resume_round=110)
    table = live_table.Table()
    first = table.play(run, 0, "start")
    assert first["round"] == 110 and first["vs"] == "start"
    bot = table.loaded[run.id][1]
    table.play(run, 1, "mixed")
    assert table.loaded[run.id][1] is bot                        # no new save: not loaded again
