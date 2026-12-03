"""The GPQA solo step (scripts/gpqa/solo_gpqa.py), offline. The questions here are made up; none is from GPQA."""
from __future__ import annotations
import csv, json, pathlib, subprocess, sys

import pytest

from scripts.gpqa.solo_gpqa import LETTERS, classify, guessing_null, load_questions, parse_answer, render

ROOT = pathlib.Path(__file__).resolve().parents[1]


def write_csv(path, n=12):
    with path.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["Record ID", "High-level domain", "Question", "Correct Answer",
                                          "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3"])
        w.writeheader()
        for i in range(n):
            w.writerow({"Record ID": f"rec{i:03d}", "High-level domain": ("Physics", "Chemistry", "Biology")[i % 3],
                        "Question": f"Made-up question number {i} zzqq?", "Correct Answer": f"right{i}",
                        "Incorrect Answer 1": f"wrongA{i}", "Incorrect Answer 2": f"wrongB{i}", "Incorrect Answer 3": f"wrongC{i}"})
    return path


def test_options_are_shuffled_the_same_way_every_time_and_the_key_follows(tmp_path):
    path = write_csv(tmp_path / "q.csv")
    a, b = load_questions(path, 131001), load_questions(path, 131001)
    assert a == b and len(a) == 12
    for i, q in enumerate(a):
        assert set(q["choices"]) == set(LETTERS) and q["choices"][q["correct"]] == f"right{i}"
        assert sorted(q["choices"].values()) == sorted([f"right{i}", f"wrongA{i}", f"wrongB{i}", f"wrongC{i}"])
    assert len({q["correct"] for q in a}) > 1                       # the correct option is not always the same letter
    assert [q["correct"] for q in load_questions(path, 5)] != [q["correct"] for q in a]
    text = render(a[0])
    assert "Made-up question number 0" in text and all(f"{L}. " in text for L in LETTERS)


def test_answers_are_read_from_json_or_a_bare_letter():
    assert parse_answer('{"answer": "c"}') == "C" and parse_answer(' {"answer":"B"} ') == "B"
    assert parse_answer("D") == "D" and parse_answer("The answer is A.") == "A"
    assert parse_answer('{"answer": "E"}') is None and parse_answer("no idea") is None and parse_answer('{"answer": 3}') is None


def test_classes():
    assert classify(8, 0, 8) == classify(7, 1, 8) == "reliable"
    assert classify(6, 2, 8) == "in_between" and classify(2, 2, 8) == "in_between" and classify(0, 5, 8) == "in_between"
    assert classify(2, 6, 8) == classify(0, 8, 8) == "trap"
    assert classify(4, 0, 4) == "reliable" and classify(3, 1, 4) == "in_between" and classify(1, 3, 4) == "trap"
    assert classify(0, 0, 0) == "no_answer"


def test_guessing_looks_in_between_with_four_attempts_but_not_reliable_or_trapped_with_eight():
    four, eight = guessing_null(4), guessing_null(8)
    assert four["some_but_not_all_correct"] == pytest.approx(1 - 0.75 ** 4 - 0.25 ** 4, abs=0.02)   # about two in three
    assert eight["reliable"] < 0.005 and eight["trap"] < 0.02 and eight["in_between"] > 0.97


def test_a_fake_run_writes_counts_and_never_the_questions(tmp_path):
    path = write_csv(tmp_path / "q.csv", n=30); out = tmp_path / "run"
    subprocess.run([sys.executable, "scripts/gpqa/solo_gpqa.py", "--mode", "fake", "--data", str(path), "--attempts", "8",
                    "--out", str(out)], cwd=ROOT, check=True, capture_output=True)
    summ = json.loads((out / "summary.json").read_text()); per = json.loads((out / "per_question.json").read_text())
    assert summ["calls"] == 240 and summ["failed_after_retry"] == 0 and len(per) == 30
    assert sum(summ["all"][k] for k in ("reliable", "in_between", "trap", "no_answer")) == 30
    assert summ["all"]["reliable"] > 0 and summ["all"]["trap"] > 0 and summ["all"]["in_between"] > 0   # the stand-in has all three
    assert set(summ["by_domain"]) == {"Physics", "Chemistry", "Biology"}
    assert sum(d["questions"] for d in summ["by_domain"].values()) == 30
    for p in per:
        assert p["answered"] == 8 and p["correct"] + p["top_wrong"] <= 8 and p["class"] in ("reliable", "in_between", "trap")
    written = "".join(f.read_text() for f in out.iterdir())
    assert "zzqq" not in written and "right1" not in written and "wrongA" not in written   # ids and letters only


def test_a_local_server_run_at_temperature_zero_is_refused(tmp_path):
    path = write_csv(tmp_path / "q.csv", n=2)
    r = subprocess.run([sys.executable, "scripts/gpqa/solo_gpqa.py", "--mode", "live", "--data", str(path),
                        "--endpoint", "http://localhost:8000/v1/chat/completions", "--out", str(tmp_path / "run")],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "temperature 0" in r.stderr
