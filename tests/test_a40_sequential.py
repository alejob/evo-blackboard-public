"""A40: reviewers in sequence against the board's independent judges. The prompts, the sharing of reviewer 1 with
judge 1, the chain's rules when a reply fails, the batch waves, and the analysis."""
from __future__ import annotations
import json, pathlib, threading

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.group_structure import render_deliberator_prompt
from scripts.a23.common import STRUCTURE, plain_board
from scripts.a40 import sequential as seq
from scripts.a40.analyze_a40 import analyze

RIGHT, WRONG, OTHER = [[2, 2], [0, 0]], [[1, 1], [0, 0]], [[3, 3], [0, 0]]
TASK = ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])], test_input=[[1, 1], [0, 0]], test_output=RIGHT)
POSTED = [{"grid": WRONG, "rationale": "copy", "confidence": "high", "exact": False}] * 3 + \
         [{"grid": RIGHT, "rationale": "recolor", "confidence": "low", "exact": True}] * 2
PARTS = (seq.SEED, "luna", "natural", "t_00", 0)


class Recorder:
    """Answers by role: judges (no previous verdict in the prompt) give `judge`, reviewers give `reviewer`. `fail` lists
    reviewer calls (counted from 1, retries included) that raise, as a failed call does."""
    def __init__(self, judge=WRONG, reviewer=RIGHT, fail=()):
        self.judge, self.reviewer, self.fail, self.seen, self.n_rev = judge, reviewer, set(fail), [], 0
        self.lock = threading.Lock()

    def complete(self, task, prompt, seed, schema, effort):
        with self.lock:
            self.seen.append((prompt, seed))
            if seq.VERDICT_INTRO in prompt:
                self.n_rev += 1
                if self.n_rev in self.fail:
                    raise RuntimeError("provider error")
                return json.dumps({"output": self.reviewer, "rationale": "r", "confidence": "high"}), 10, 5
            return json.dumps({"output": self.judge, "rationale": "j", "confidence": "medium"}), 10, 5


def test_without_a_verdict_the_reviewer_prompt_is_the_board_prompt_and_with_one_it_adds_only_the_verdict():
    view = seq.views(POSTED, PARTS)[1]
    board = render_deliberator_prompt(TASK, view, STRUCTURE)
    assert seq.render_reviewer_prompt(TASK, view, None) == board
    with_v = seq.render_reviewer_prompt(TASK, view, {"grid": OTHER, "rationale": "because", "confidence": "low"})
    head, tail = board.rsplit("\n\n", 2)[0], "\n\n".join(board.rsplit("\n\n", 2)[1:])
    assert with_v.startswith(head) and with_v.endswith(tail)
    added = with_v[len(head):-len(tail)]
    assert seq.VERDICT_INTRO in added and "## The previous reviewer's verdict (2x2)" in added
    assert "Rationale: because" in added and "Stated confidence: low" in added
    assert with_v.count("## Proposal ") == board.count("## Proposal ")


def test_the_judges_are_plain_boards_calls_exactly_and_reviewer_one_is_judge_one():
    a, b = Recorder(), Recorder()
    plain_board(a, TASK, POSTED, PARTS, {}, "medium", [])
    res = seq.pair_board(b, TASK, POSTED, PARTS, {}, "medium", [])
    assert b.seen[:5] == a.seen                      # five judges: plain_board's prompts and seeds, in order
    assert len(b.seen) == 9                          # then four reviewers; reviewer 1 is judge 1's call
    assert all(seq.VERDICT_INTRO in p for p, _ in b.seen[5:])
    assert all("Rationale: j" in p for p, _ in b.seen[5:6])   # reviewer 2 reads judge 1's verdict
    assert all("Rationale: r" in p for p, _ in b.seen[6:])    # later reviewers read the reviewer before
    assert res["board_correct"] is False and res["chain_last_correct"] is True
    assert res["chain_correct"] == [False, True, True, True, True]
    assert res["chain_kept_verdict"] == [None, False, True, True, True]
    assert res["chain_saw_correct"] == [None, False, True, True, True]


def test_a_failed_reviewer_is_skipped_the_next_sees_the_latest_readable_verdict_and_the_last_readable_one_answers():
    m = Recorder(fail=(3, 4, 5, 6))   # reviewer 4 and its retry, then reviewer 5 and its retry, fail
    res = seq.pair_board(m, TASK, POSTED, PARTS, {}, "medium", [])
    assert res["chain_correct"][:3] == [False, True, True] and res["chain_correct"][3:] == [False, False]
    assert res["chain_last_correct"] is True          # reviewer 3's verdict stands
    assert res["failed"]["reviewers"] == 2


class Server:
    """Stands in for the batch endpoint: judges answer WRONG, reviewers (prompts with a verdict) answer RIGHT."""
    def __init__(self):
        self.batches = []; self.lock = threading.Lock()

    def __call__(self, method, url, payload, key, timeout):
        with self.lock:
            if method == "POST":
                self.batches.append(payload); return {"id": f"b{len(self.batches)}", "status": "validating"}
            reqs = self.batches[int(url.rsplit("/b", 1)[1]) - 1]["requests"]
            results = []
            for r in reqs:
                rev = seq.VERDICT_INTRO in r["body"]["messages"][0]["content"]
                text = json.dumps({"output": RIGHT if rev else WRONG, "rationale": "x", "confidence": "high"})
                results.append({"custom_id": r["custom_id"], "error": None, "response": {"status_code": 200, "body": {
                    "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 5, "cost": 0.001}}}})
            return {"id": url.rsplit("/", 1)[1], "status": "completed", "results": results, "usage": {"cost": 0.001 * len(reqs)}}


def test_batch_waves_send_the_judges_together_then_one_reviewer_a_board_per_wave_and_the_final_read_sends_nothing(tmp_path, monkeypatch):
    from scripts.group_structure_evolution import LiveModel
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    server = Server(); quick = lambda s: threading.Event().wait(0.002)  # noqa: E731
    model = LiveModel("anthropic/claude-haiku-5.5", 64, None, 1.0, 1.0, extra_body={"top_p": None, "seed": None},
                      batch=dict(provider="anthropic", http=server, flush_seconds=0.15, max_hold_seconds=5.0, poll_seconds=0.01,
                                 tick_seconds=0.01, sleep=quick, cache=str(tmp_path / "cache"), sync_below=0))
    U = [{"model_set": "haiku", "part": "natural", "problem_id": "t_00", "source": "arc1", "board": i, "posted": POSTED} for i in range(4)]
    seq.queue_waves(model, U, {"t_00": TASK}, "medium")
    assert [len(b["requests"]) for b in server.batches] == [20, 4, 4, 4, 4]
    calls: list = []
    rows = [seq.pair_board(model, TASK, u["posted"], seq.seed_parts(u), {}, "medium", calls, parallel=True) for u in U]
    assert len(server.batches) == 5 and len(calls) == 36
    assert all(not r["board_correct"] and r["chain_last_correct"] for r in rows)


def test_analysis_reads_the_registered_contrast_and_the_conditional_rows():
    rows = []
    for t in range(8):
        for b in range(6):
            j1 = b % 2 == 0
            rows.append({"model_set": "luna", "part": "natural", "problem_id": f"t{t}", "k_posted": 1 + b % 3, "vote5_correct": False,
                         "judges_correct": [j1, True, True, False, False], "board_correct": True,
                         "chain_correct": [j1, j1, j1, j1, j1], "chain_last_correct": j1, "chain_vote_correct": j1,
                         "chain_kept_verdict": [None, True, True, True, True], "chain_saw_correct": [None, j1, j1, j1, j1],
                         "failed": {"judges": 0, "reviewers": 0}, "tokens": {"judges": {"prompt": 50, "completion": 5}, "reviewers": {"prompt": 44, "completion": 4}}})
    res = analyze(rows, draws=300)["luna"]["natural"]
    assert res["boards"] == 48 and res["tasks"] == 8
    assert abs(res["primary_board_minus_chain"]["mean"] - 0.5) < 1e-9
    assert res["primary_board_minus_chain"]["ci95"][0] > 0
    assert res["when_reviewer1_wrong"]["boards"] == 24 and res["when_reviewer1_wrong"]["chain_last"] == 0.0
    assert res["reviewer2_keeps_verdict_when_reviewer1_wrong"] == 1.0
