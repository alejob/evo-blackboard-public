# A19: a tool for the checker, crossed with division of labor (registered 2026-10-03, before any full-run call)

> **Status: registered 2026-10-03 at 13:50 EDT, before any full-run call.** Written and fake-tested offline earlier that day. Registered after the main seat's review of the locked box, the live smoke test below and the cost line. Results are appended below; nothing above them changes.
>
> **Review by the main seat (2026-10-03, before any live call):**
> - The box was attacked independently with the validator and restricted namespace switched off. Reading `.env`, listing the home folder, a network connection, a file write and a subprocess all failed with PermissionError; the environment was empty; an infinite loop was killed at 6.0 s; a memory bomb was killed at about 520 MB; an ordinary transpose ran.
> - Two changes, both before any live call:
>   1. The validator allows a lone `_` and eleven more harmless built-in names (`str float iter next Exception ValueError IndexError KeyError TypeError StopIteration ZeroDivisionError`), so ordinary grid code is not refused. Every other underscore name, `print`, `open`, `type`, `getattr` and every other exception name stay refused. A new box test runs a program that uses all the added names.
>   2. The tool report shows example-by-example lines only under FITS and FAILS. Under COULD NOT VERIFY it shows only the reason, because those lines describe a program that is not shown to be the proposal's rule.
> - Confirmed as specified: a crash on an example never counts as wrong.
> - Suite: 661 passed, 1 skipped.

Exploratory. Condition `a19_tool_two_by_two_v1`. Kevin approved the design and running model-written code on his Mac (2026-10-03: "Yes, you can run the model written code on my Mac, and we can do the 2x2"). Follows A18 (`docs/exploratory_a18_refuters_2026-10-02.md`), which closed with: "Gains from [division of labor] usually come from a specialist's advantage: skill, tools or time. A natural next test gives the refuter one, such as ... a tool that runs the proposed rule on the worked examples."

## Question

A18's refuters checked each posted answer against the worked examples by judgment. They rescued boards under a false consensus (+10.8 points [+1.4, +20.7]), but they were unreliable. They passed only 74 to 76 percent of correct proposals and 34 to 56 percent of wrong ones, and the divided board never beat the plain board on the reward curve. Does the specialist pay once it has capital, a tool that runs the proposed rule? Is that because of the tool or because of the specialization? A two-by-two separates the two.

## Design: the two-by-two (GPT-6 Luna, 10 agents, the same five posted proposals in every cell)

| | No tool | Tool (rule runner) |
| --- | --- | --- |
| **Generalists** | **G0**: plain board, 5 deliberators (measured: A17 part 1, A10 curve) | **G1 (new)**: 3 generalists, each codes then decides (6 calls) |
| **Specialists** | **S0**: 2 refuters + 3 deciders (measured: A18) | **S1 (new)**: 2 coders + 3 deciders (5 calls) |

- **S1, 5 calls per board.**
  - 2 coders (1 call each) each write, for each of the 5 posted proposals, a Python function `transform(grid)` implementing that proposal's rule.
  - The box runs every program on every worked example's input and on the test input.
  - 3 deciders (1 call each) see the proposals with both coders' tool reports. Their plurality is the board's answer.
- **G1, 6 calls per board.**
  - 3 generalists. Each makes one coding call (the coder prompt), and its programs run in the box.
  - Then the same agent makes one decide call that sees only its own tool report.
  - The plurality of the 3 decisions is the board's answer.
- **Comparison arms derived in the analysis:**
  - G1(2) is every 2-of-3 subset of G1's generalists (4 calls). G1(2) and G1(3) bracket S1's 5 calls.
  - G0(3) is every 3-of-5 subset of G0's deliberators, as A18 did.
- **No repair round.** Calls stay matched to the earlier cells. A round in which a coder sees its failing program's report and tries again is future work.
- **Order.** Every coder, decider and generalist call sees the posted proposals in its own seeded order (A18's convention). Proposals are shown with rationale and stated confidence, as in G0 and S0. No worker ever sees the test output or which proposals are correct.

## Roles and the tool report

Implemented in `evo_blackboard/experiments/tool_roles.py` (prompts, schema, parser, report) and `evo_blackboard/experiments/rule_runner.py` (the box and the verdict). Additive: nothing existing changes.

- **Coder.** Sees exactly what A18's refuter sees: the task (instructions, worked examples, test input) and the five proposals.
  - Told not to solve the task or propose an answer.
  - For each proposal, writes `transform(grid)` implementing the rule its author used, inferred from the proposed test output and the rationale, "as the author intended, even if you think it is wrong".
  - Told not to hard-code output grids or special-case inputs.
  - The prompt states the allowed Python subset: Python 3.9; six modules; the whitelisted built-ins by name; no classes, `with`, `global`, `async`, annotations, `.format`, or names starting with an underscore (a lone `_` is allowed); only the program, with no test code, prints or `if __name__` block.
  - Strict JSON reply `{"programs": [{"proposal": i, "code": "..."}, ...]}`, one entry per proposal, under a strict schema. A tolerant parser marks unreadable entries; that proposal gets no program.
- **Verdict rule** (implemented exactly in `rule_runner.judge`), for one coder's program on one proposal:
  - **FITS:** the output on the test input equals the proposal's posted grid exactly, and every worked example's output is reproduced exactly.
  - **FAILS:** the output on the test input equals the posted grid, and at least one worked example comes out as a valid grid that is wrong. The report says which examples, and either how many cells differ or the shape mismatch.
  - **COULD NOT VERIFY:** anything else. That covers:
    - no program;
    - the validator rejected the program;
    - it failed to load, crashed, timed out, or hit the memory or output limit;
    - it returned an invalid grid or no output on the test input;
    - its test output is not the posted grid;
    - the proposal is unreadable;
    - a test match where no example is wrong but at least one could not be checked (crash, timeout or invalid grid on that example).
  - A crash on an example never counts as "wrong": FAILS needs a definite wrong answer.
- **Tool report.** Plain lines per proposal per program:
  - "reproduces this proposal's posted answer: yes/no" (with the reason when there was no test output);
  - under FITS and FAILS only, per worked example: "pass", "fail (7 of 81 cells differ)", "fail (shape mismatch: expected 3x3, got 4x4)", or "could not be checked (it crashed)";
  - under COULD NOT VERIFY, only the reason (for example "not checked: a worked example could not be checked");
  - the verdict.
- **Deciders.**
  - *S1:* A18's decider prompt, with both coders' reports under each proposal ("Coders can be wrong too").
  - *G1:* the plain board's deliberator prompt, with the agent's own report under each proposal ("Your programs can be wrong too").
  - Both state the verdict rule in plain words before the proposals: a FAILS means a program that reproduces this proposal's answer gets a worked example wrong; COULD NOT VERIFY says nothing about the proposal, for or against.
  - Both keep the designated board's reply format (grid, rationale, confidence), so answers are scored exactly like G0's and S0's.

## The locked box (`evo_blackboard/experiments/rule_runner.py`, `rule_runner_child.py`)

Model-written code runs only inside the box, one child process per program. Defense in depth, outside in:

1. **Process control (parent).**
   - The child is launched with an empty environment, a fresh temporary working folder, and the program and inputs as JSON on stdin; results come back as JSON lines on stdout.
   - A 6-second wall-clock timeout kills the child's whole process group.
   - Stdout is capped at 2 MB.
   - A memory watchdog reads the child's physical footprint (macOS `proc_pid_rusage`) every 10 ms and kills it above 512 MB. macOS 26 refuses `RLIMIT_AS` and `RLIMIT_DATA` (EINVAL), so the child cannot cap its own memory.
   - At most 8 boxes run at once (`--box-parallel`).
   - The parent re-checks every grid the child returns.
2. **OS sandbox.** `sandbox-exec` with the profile below, around the Command Line Tools Python 3.9 (outside `/Users`), run with `-I -S -B`.
3. **Inside the child, before the program runs.**
   - Sandbox canaries: listing `/Users`, writing in its folder and opening a loopback socket must all fail with a permission error, or the child refuses to run anything (fail closed).
   - Limits: CPU time (soft limit at the timeout, hard limit 1 s later; SIGXCPU is reported as a timeout), processes 0, core files 0, file descriptors 64, recursion 5,000.
   - The program then runs with only the whitelisted built-ins and an import hook that hands out stripped copies of the six modules. For example, the program gets no `copy.types`, no `operator.attrgetter`/`methodcaller`, and no `functools.wraps`.
4. **Validator** (`rule_runner_child.validate`, run in the parent and again inside the child under Python 3.9):
   - at most 20,000 characters, parsed with the Python 3.9 grammar;
   - a top-level `def transform(grid)`;
   - only the six modules may be imported;
   - an allowlist of syntax: no classes, `global`, `with`, `async` or `await`, and no `yield` in a lambda;
   - no name, attribute, keyword or import alias starting with an underscore, except a lone `_`;
   - no attribute that reaches frames, code objects, module internals or calls by name (`gi_frame`, `f_back`, `f_globals`, `format`, `mro`, `attrgetter` and similar);
   - no string constant containing a double underscore;
   - every free name must be defined in the program, imported, or one of the whitelisted built-ins: `len range enumerate zip min max sum sorted reversed list tuple dict set frozenset abs any all map filter int bool divmod round isinstance str float iter next Exception ValueError IndexError KeyError TypeError StopIteration ZeroDivisionError True False None`.

**Final sandbox profile** (`rule_runner.PROFILE`; the bracketed paths are the Command Line Tools framework, its `python3.9` and the `Python.app` binary it re-executes):

```
(version 1)
(allow default)
(deny network*)
(deny file-write*)
(deny file-read-data)
(allow file-read-data (literal "/") (subpath "<CLT Python3.framework>") (subpath "/usr/lib") (subpath "/System/Library")
    (subpath "/System/Volumes/Preboot/Cryptexes") (subpath "/private/var/db/dyld")
    (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random"))
(deny file-read* (subpath "/Users"))
(deny file-read* (subpath "/Volumes"))
(deny process-fork)
(deny process-exec)
(allow process-exec (literal "<python3.9>") (literal "<Python.app/Contents/MacOS/Python>"))
(deny signal) (allow signal (target self))
(deny process-info*) (allow process-info* (target self))
(deny mach-lookup) (deny mach-register) (deny ipc-posix*) (deny ipc-sysv*) (deny system-socket) (deny iokit-open)
(deny sysctl-write) (deny nvram*) (deny user-preference*) (deny appleevent-send) (deny lsopen)
(deny distributed-notification-post) (deny job-creation)
```

What the baseline profile (the main seat's) let through and this one closes:
- exec of another binary (`/bin/echo` ran);
- Mach service lookups, which reach the system's name resolver and other services (such as opening a URL in another app);
- signals to other processes;
- reading files outside `/Users`, such as `/etc` and other apps' temporary folders.

**Hostile tests** (`tests/test_rule_runner.py`). Each fixture returns only a code (refused, succeeded, other), never file contents. The access tests (files, network, processes, signals, environment, stdout) run with the validator, restricted namespace and child limits switched off, through a test-only entry point that refuses to run outside pytest, so each shows what the OS sandbox and process controls stop on their own. The resource tests (timeout, memory, recursion, non-grid returns) go through the production path with every layer on, and one memory bomb also with the inner layers off. All pass:
- reading `/Users/kvallier/Desktop/evo-blackboard/.env`, directly and through `/System/Volumes/Data/...`: refused;
- listing `/Users`, reading `/etc/hosts`, listing `/private/tmp`: refused;
- writing in `/tmp`, in the home folder and in the box's own folder: refused, and no file appears;
- TCP connect to a listener the test opened on 127.0.0.1, and a UDP send: refused, and the listener sees no connection;
- `os.fork`, `subprocess.run`, `os.posix_spawn`, `os.execv`: refused;
- signalling the parent: refused;
- the environment: empty apart from at most `__CF_USER_TEXT_ENCODING` and `LC_CTYPE`;
- an infinite loop: killed at the 1-second test timeout (about 1.0 s);
- memory bombs (`[0] * 10**10`, an appending loop, a 10 GB bytearray touched page by page): killed at about 520 to 560 MB, with the parent unaffected;
- 100 MB written to stdout: cut off at 2 MB, the child killed;
- unbounded recursion: reported as a RecursionError on each input;
- non-grid returns (a string, `None`, empty, ragged, 10, -1, `True`, 1.0, tuple rows, 31 rows, 31 columns): each flagged with its reason;
- with the validator off, a classic escape (`().__class__.__base__.__subclasses__()` to `os`'s own namespace) still cannot open `.env` or fork;
- with the validator off but the restricted namespace on, `import os`, `open`, `copy.types`, `operator.attrgetter` and `class` all fail;
- the child re-validates under Python 3.9 (a Python 3.12-only f-string is rejected inside the child);
- run without `sandbox-exec`, the child refuses before loading the program;
- junk, deeply nested JSON and forged result lines on stdout never break the parent: the runner's own result line wins, and any grid is re-checked;
- SIGTERM to a runner (how a stop rule ends a run) kills its running boxes and removes their folders, and no box starts once the run is stopping.

Counts: 36 box-layer tests (above), 50 validator tests and 5 end-to-end tests. The validator tests:
- 40 hostile or unsupported constructs refused. A lone `_` and the eleven added built-in names are accepted (review change), and a box test runs a program that uses them;
- 8 ordinary ARC programs accepted: transpose, recolor, flood fill, crop to bounding box, tile and three more;
- pathological sources never make the validator raise.

End-to-end tests:
- a correct transpose gives FITS;
- a program reproducing the posted answer but breaking one example gives FAILS;
- a program that does not reproduce the posted answer gives COULD NOT VERIFY;
- the other COULD NOT VERIFY paths.

**Fail closed in the runners:**
- the box must pass a self-check before any model call;
- the child refuses without the sandbox;
- a run aborts itself if the box (not the programs) fails on more than 2 percent of programs, after 20 failures;
- on SIGTERM or SIGINT the runners stop new boxes, kill the running ones and exit, so no program outlives its memory watchdog;
- the runners refuse to write into an output folder that already holds a run.

## Part 1: the tool on the planted boards

- **Boards:** A17's exactly: same tasks (64 in version A, 63 in version C), k = 0 to 5 correct of 5 posted, 3 boards per task and k, seed 117001, 2,286 boards. The runner rebuilds them with A17's code and refuses to start unless every board's posted proposals match A17's committed rows (sources, seeds and correctness). The analysis also checks them against A18's rows.
- **Calls:** S1 11,430 (4,572 coder + 6,858 decider) and G1 13,716 (6,858 coding + 6,858 decide), 25,146 in all. Programs: 57,150.
- **Script:** `scripts/a19/planted_tool.py`.

## Part 2: the tool on the 10-agent curve

- **Pools:** every pool of Luna 6's 10-agent curve (A10: 158 tasks, 3 pools each, 474 pools). The posted proposals are each pool's first five, read from A10's call logs with A18's own loader; the runner refuses to start unless the pool set and every pool's posted correctness match A18's committed rows.
- **Calls:** S1 2,370 and G1 2,844, 5,214 in all. Programs: 11,850. Seed 119002.
- **Comparisons:** G0 = A10's plain board (5 + 5, reasons and confidence), voting among 10 (A10), S0 = A18's divided board, on the same pools.
- **Script:** `scripts/a19/curve_tool.py`.

## Logs

Append-only and flushed record by record, so a stopped run loses nothing that finished:
- `calls_partial.jsonl`: every model call, with the programs each coder returned;
- `programs.jsonl`: every program, its validator result, its box outcome per input (grids packed as digit rows) and its verdict, so the analysis can recompute every verdict;
- `rows_partial.jsonl`: one row per finished board.

Each worker thread takes one board through its whole pipeline, so finished boards accumulate in order. At the end: `calls.jsonl`, `rows.jsonl`, `summary.json`.

## Endpoints (fixed at registration)

Analysis: `scripts/a19/analyze_a19.py`, fake-tested on fake runs of both parts before any live call.
- Task-clustered bootstrap, A18's: tasks resampled, a task keeps all its boards. 10,000 draws, seed 20261003.
- ARC-AGI-1 and ARC-AGI-2 are never pooled.

- **Primary (part 1):** version A (natural wrong answers), ARC-AGI-1, boards with k = 1 or 2. S1 board accuracy minus G0 (A17's plain board on the same boards). **Success:** the 95 percent interval lies above 0.
- **Secondary, descriptive:**
  - **The two-by-two:** on that slice, on version C and at k = 0, per benchmark:
    - S1 − S0 (the tool's effect for specialists);
    - G1(3) − G0(3) (the tool's effect for generalists, against A17's deliberators cut to 3, as A18 did);
    - S1 − G1(3) and S1 − G1(2) (specialization given the tool);
    - the interaction (S1 − S0) − (G1(3) − G0(3));
    - also all k, by k, and S0 − G0 for reference.
  - **Verdict quality per cell:** FITS, FAILS and COULD NOT VERIFY rates on correct and on wrong proposals, and fidelity (the program reproduced the posted answer).
  - **Program diagnostics:**
    - box outcomes;
    - the commonest validator refusals;
    - the share of FAILS that come from constant-output programs, a hard-coding check;
    - program sizes.
  - **The drop rate:** board wrong where the vote on the same board is right, per arm.
  - **Part 2:** S1 and G1 against the plain board, voting among 10 and S0, all tasks and by A10 solve-rate band (below 5, 5 to 50, above 50 percent), per benchmark; per-task estimates.
  - **Tokens per board per cell:** S1 and G1 from A19's logs; G0 and S0 from A17's, A18's and A10's logs on the same boards; the posted proposals' own tokens (shared) for part 2. Alejandro asked for token use.
- **Gate for a next step** (evolution with a role gene), descriptive: on part 2, ARC-AGI-1, all tasks, S1 beats G0 with the interval of S1 − G0 above 0, and S1 beats G1(3).

## Predictions (fixed at registration)

- A program that reproduces a wrong answer usually cannot also reproduce every worked example. So among programs faithful to the posted answer, FAILS should be much more common on wrong proposals than on correct ones, and FITS the reverse. That would be a cleaner signal than A18's judged verdicts.
- **Primary:** S1 beats G0 on version A, ARC-AGI-1, k = 1 or 2, with the interval above 0.
- **Descriptive expectations:**
  - the tool helps specialists (S1 > S0), and S1's drop rate is below S0's 18 to 22 percent;
  - whether specialization still pays given the tool (S1 against G1(2) and G1(3)) is the open question this design exists to answer.

## Smoke test (main seat, before registration)

Part 1, live, version A, first 2 tasks, one board per k: 12 boards, 132 calls (60 S1, 72 G1), about $0.5:

```
../evo-blackboard/.venv/bin/python scripts/a19/planted_tool.py --mode live --versions A --limit-tasks 2 --boards 1 --concurrency 12 --out runs/a19/smoke
../evo-blackboard/.venv/bin/python scripts/a19/analyze_a19.py --planted runs/a19/smoke --out runs/a19/smoke_analysis.json
```

Things to read off before registering:
- the coder replies are readable (`coder_unreadable`, `coder_incomplete` in the summary);
- the validator rejection rate and its reasons (`programs.top_validator_refusals`). If the lone-`_` or exception-name refusals dominate, decide on the whitelist now;
- the box outcomes (`box_status`) and seconds per program;
- verdict quality on correct and wrong proposals;
- prompt and completion tokens per coder call, which fixes the cost line.

The smoke boards are not part of the analysis; the full run redraws every call with the registered seeds.

**Smoke result (2026-10-03, 13:34 to 13:48; $0.48 by this key's usage, $0.47 at list price):**
- **Calls:** 132, none failed or retried, no length-outs. Every coder reply was readable and complete.
- **Programs:** 300. 299 ran; the validator refused 1, for a syntax error (an unclosed parenthesis). There were no refusals of underscore or exception names, so the whitelist stands.
- **Box:** 0.14 seconds per program on average, peak memory 13 MB, no timeouts.
- **Verdicts.** One ARC-AGI-1 task and one ARC-AGI-2 task, so this checks the plumbing only.
  - On the ARC-AGI-1 task, S1's programs gave FITS to 90% of correct proposals and 17% of wrong ones; G1's gave 84% and 2%.
  - On the ARC-AGI-2 task: 57% and 0% (S1), 49% and 0% (G1).
  - No FAILS came from a constant-output program.
- **Tokens per call (prompt, completion):**
  - coder: about 6,300 and 8,400 (completion 4,800 to 14,800);
  - S1 decider: 6,600 and 3,500;
  - G1 coding: 6,300 and 8,500;
  - G1 decide: 6,400 and 3,900.
- **Time:** 13.9 minutes for 12 boards in parallel. A board's 11 calls run one after another, about 14 minutes per board.

## Cost, time and stop rules

- **Cost, from the smoke test:** about $111 at GPT-6 Luna's list price ($0.10 and $0.50 per million tokens), and about $113 by this key's usage (the smoke's usage ran 2.4% above list).
  - **Basis:** the smoke's tokens per call by role, times the registered calls over both parts: 5,520 coder, 8,280 S1 decider, 8,280 G1 coding and 8,280 G1 decide.
  - **Scaling:** the two smoke tasks are smaller than average. The projection is scaled to all tasks by A18's own ratios for the same views of the same boards: prompts 1.24 to 1.26 times longer over all tasks, completions 0.88 times for checkers and 1.16 times for deciders.
  - **Range:** unscaled, $108; with coder completions left unscaled, $118. Both are below the $130 above which Kevin is asked first.
- **Time:** about 4 hours for part 1 and 1 hour for part 2, both at once, at 128 boards in flight each. A board's 11 calls run one after another. The box adds about 0.14 seconds per program, at most 8 at a time per process.
- **Disk:** the fake runs wrote about 200 MB of logs for part 1 and 40 MB for part 2 (`runs/` is not committed). The live logs should be of the same order.
- **Stop rules:**
  - Stop both runs if the account balance falls below $60, or if this key's spend since launch passes $150. The watcher `scripts/a19/run_and_watch.py` launches both runs and enforces this. It follows A18's pattern with the ceiling raised from $80 to $150, and signals each run's whole process group.
  - A run with more than 10 percent failed calls after retry is reported as not interpretable.
  - A run whose box fails (refusals, launch failures) on more than 2 percent of programs aborts itself.

## Launch commands (after registration)

The first line is the watcher. It runs `planted_tool.py --mode live --concurrency 128 --out runs/a19/planted` and `curve_tool.py --mode live --seed 119002 --concurrency 128 --out runs/a19/curve`, each in its own session, under one `caffeinate`. The second line is the analysis.

```
caffeinate -is ../evo-blackboard/.venv/bin/python -u scripts/a19/run_and_watch.py > runs/a19/watch_stdout.log 2>&1
../evo-blackboard/.venv/bin/python scripts/a19/analyze_a19.py --planted runs/a19/planted --curve runs/a19/curve --out runs/a19/analysis.json
```

## Fake runs (offline, before any live call)

Both parts ran end to end offline on the final code, at the same time, as the launch commands will run them (2026-10-03, 33 minutes on this Mac).

- **Fixtures.** The fake coders' programs come from fixtures: a lookup table that fits, one that reproduces only the posted answer, identity, a crash, a refused import, an invalid grid, an endless loop, and missing entries. Some replies are unreadable or fail transport. The fake deciders improve with the number of proposals they see. So the fake numbers check the plumbing and say nothing about the hypothesis.
- **Part 1.**
  - All 2,286 boards rebuilt and matched to A17's rows.
  - 25,146 calls: 60 retried after a simulated transport failure, none failed after retry, 98 coder replies unreadable by design.
  - 57,150 programs boxed: 48,709 ran, 4,582 refused by the validator, 103 timed out.
  - Verdicts: S1 6,858 FITS, 5,655 FAILS, 10,347 COULD NOT VERIFY; G1 10,267, 8,522, 15,501.
  - 0.24 seconds per program on average, with 16 boxes on 10 cores.
  - Logs: calls 90 MB, programs 101 MB, rows 3.6 MB.
- **Part 2.** 474 pools matched to A18's rows; 5,214 calls; 11,850 programs (9,872 ran, 915 refused, 20 timed out); 8 minutes. Logs: 17 MB, 19 MB, 0.7 MB.
- **Analysis.** `analyze_a19.py` ran on both parts in a minute and produced every endpoint. Run as two processes (`--cells S1`, `--cells G1`), the cells merge to exactly the joint run's results.
- **Stopping.** A fake run sent SIGTERM part way exits at once (code 143), with no box left running and no folder left behind (three trials).

## Not in this version

- A repair round (a coder sees its own failing report and tries once more).
- A second model.
- Evolution with a role gene: A18's step 3, gated on part 2 above.

## Results (added 2026-10-03 16:38; nothing above was changed)

Both runs launched at 13:51:57. Part 2 finished at 14:28, after 36.5 minutes, and part 1 at 16:30, after 158 minutes.
- **Calls:** 30,360, with no failed calls after retry and no length-outs.
  - In part 1, 8 coder replies covered fewer than 5 proposals; in part 2, 210 did and 10 were unreadable.
  - Their missing programs count as COULD NOT VERIFY, as registered.
- **Programs:** 69,000 boxed.
  - 68,385 ran, 188 were refused by the validator (0.3%; the commonest reason was an unknown name) and 80 timed out.
  - The box itself never failed. Peak memory was 206 MB, under the 512 MB limit.
- **Cost:** $111.58 by this key's usage, against a projection of $113. At list price the summaries give $88.04 and $17.39.
- **Outputs:** `docs/a19_data/` holds rows and summaries of both parts, and `analysis.json`. The analysis rebuilds `analysis.json` byte for byte from the raw runs.

**Primary: not met.** Version A (natural wrong answers), ARC-AGI-1, one or two correct answers posted: the specialists with the tool (S1) beat the plain board (G0) by **+1.8 points [−6.3, +9.9]**.

**Part 1, planted boards** (percentage points; task-clustered 95% intervals):

| | A, ARC-AGI-1 | A, ARC-AGI-2 | C, ARC-AGI-1 | C, ARC-AGI-2 |
| --- | --- | --- | --- | --- |
| k = 1 or 2: S1 − G0 (the primary is the first cell) | +1.8 [−6.3, +9.9] | −13.6 [−22.8, −4.3] | **+20.3 [+11.3, +29.3]** | +3.9 [−9.0, +16.7] |
| The tool for specialists, S1 − S0 | +4.1 [−4.1, +12.2] | −1.2 [−11.1, +8.0] | +9.5 [+0.9, +18.0] | −3.9 [−15.4, +8.3] |
| The tool for generalists, G1(3) − G0(3) | +7.0 [−0.9, +14.9] | −5.9 [−13.4, +0.9] | +11.4 [+3.8, +18.8] | +4.6 [−2.8, +12.2] |
| Specialization given the tool, S1 − G1(3) | +0.5 [−5.4, +6.3] | +2.5 [−5.6, +11.1] | **+10.8 [+4.1, +17.6]** | +3.2 [−5.8, +12.2] |
| S1 − G1(2) | +8.9 [+3.5, +14.3] | +11.1 [+2.9, +20.0] | +13.4 [+7.2, +19.8] | +9.4 [+0.2, +18.8] |
| Interaction, (S1 − S0) − (G1(3) − G0(3)) | −2.9 [−11.5, +5.5] | +4.6 [−5.2, +15.5] | −1.9 [−11.5, +7.8] | −8.4 [−20.6, +3.0] |
| k = 0 (no correct answer posted), accuracy: S1 / S0 / G0 | 32.4 / 33.3 / 36.9 | 42.0 / 28.4 / 40.7 | 24.3 / 19.8 / 9.0 | 24.4 / 20.5 / 11.5 |
| All boards: S1 − G0 | −3.5 [−8.4, +2.0] | −12.6 [−19.3, −6.4] | +6.5 [+1.8, +11.1] | −7.5 [−13.5, −1.5] |
| Board wrong where the vote is right: S1 / G1(3) / S0 / G0 | 18.6 / 25.1 / 22.0 / 13.4 | 26.0 / 29.1 / 18.0 / 9.9 | 15.6 / 18.3 / 17.7 / 9.9 | 28.6 / 25.2 / 18.4 / 6.8 |
| Tokens per board, relative to G0: S1 / G1 | 1.15 / 1.40 | 1.16 / 1.42 | 1.15 / 1.39 | 1.19 / 1.45 |

**Verdict quality** (S1's programs, percent of programs on correct / on wrong proposals; G1's are within a few points):

| | A, ARC-AGI-1 | A, ARC-AGI-2 | C, ARC-AGI-1 | C, ARC-AGI-2 | Curve, ARC-AGI-1 | Curve, ARC-AGI-2 |
| --- | --- | --- | --- | --- | --- | --- |
| FITS | 58.8 / 4.3 | 29.3 / 3.7 | 60.9 / 9.1 | 30.7 / 6.2 | 79.4 / 3.0 | 41.7 / 1.6 |
| FAILS | 21.8 / 25.8 | 21.0 / 18.0 | 20.5 / 44.5 | 20.5 / 26.1 | 9.3 / 22.1 | 26.8 / 21.4 |
| COULD NOT VERIFY | 19.4 / 70.0 | 49.6 / 78.2 | 18.6 / 46.4 | 48.8 / 67.7 | 11.3 / 74.9 | 31.5 / 77.0 |

For comparison, A18's refuters, judging by eye, passed 74 to 76% of correct proposals and 34 to 56% of wrong ones.

**Part 2, the 10-agent curve** (same pools, same posted proposals):

| Measure | ARC-AGI-1 | ARC-AGI-2 |
| --- | --- | --- |
| S1 − G0, all tasks (gate) | −5.4 [−10.1, −1.0] | −2.3 [−8.5, +3.4] |
| S1 − G1(3), all tasks (gate) | −1.0 [−5.4, +3.0] | 0.0 [−6.2, +6.2] |
| S1 − S0, all tasks | −3.4 [−7.4, +0.3] | +4.5 [−2.8, +12.4] |
| G1(3) − G0(3), all tasks | −0.8 [−4.9, +3.6] | −0.6 [−5.3, +4.4] |
| S1 − G0, middle band (solo 5 to 50%) | −14.1 [−27.3, −2.0] | −5.0 [−21.7, +10.0] |
| Middle band, minus voting among 10: S1 / G0 | +3.0 [−10.1, +16.2] / +17.2 | +16.7 [−5.0, +38.3] / +21.7 |
| Board wrong where the vote is right: S1 / S0 / G0 | 8.2 / 2.5 / 3.2 | 14.7 / 23.5 / 5.9 |
| Tokens per pool, relative to G0: S1 / G1 | 1.12 / 1.36 | 1.09 / 1.31 |

**Gate for evolution with a role gene: not met.** S1 − G0 on ARC-AGI-1 is below 0 and S1 − G1(3) is −1.0.

**Reading.**
- **The tool's FITS is a strong signal.**
  - On version A, ARC-AGI-1, a FITS is 14 times as common on a correct proposal as on a wrong one (59% against 4%), and on the curve 26 times (79% against 3%).
  - No judge in A18 came close.
- **Its FAILS says little about the proposal, and its COULD NOT VERIFY leans wrong.**
  - On version A, ARC-AGI-1, FAILS is about as common on correct proposals (22%) as on wrong ones (26%). COULD NOT VERIFY is 3.6 times as common on wrong ones.
  - The registered prediction holds only among faithful programs: FAILS on 27% of faithful programs for correct proposals against 86% for wrong ones. Most programs for wrong proposals never reproduce the posted answer, so they show COULD NOT VERIFY, not FAILS.
  - A program can reproduce a correct answer and still miss a worked example when the coder's version of the rule is incomplete.
  - The decider prompt says COULD NOT VERIFY says nothing about the proposal, and describes FAILS as a program that gets a worked example wrong. In these data the reverse is closer to true.
- **Post hoc, version A, ARC-AGI-1, boards with 1 to 4 correct answers posted (444):**
  - When a program gave a correct proposal a FITS, the specialists' board was right 82 to 85% of the time.
  - When the correct proposals got FAILS and no FITS, 60%. When they got only COULD NOT VERIFY, 34%.
  - In 72 of these boards the specialists dropped a correct vote. The correct answer had FAILS and no FITS in 31 of them, only COULD NOT VERIFY in 15, and a FITS in 26.
- **Where the tool pays: breaking a false consensus.**
  - In version C, ARC-AGI-1, with one or two correct answers posted, S1 beats the plain board by 20 points, the refuters without a tool by 9.5 and generalists with the same tool by 10.8.
  - This is the one cell where specialization pays given the tool.
  - When every wrong slot repeats one answer, FAILS lands on wrong proposals twice as often as on correct ones (45% against 21%), so leaning on it pays.
  - With no correct answer posted, the specialists' board finds the answer 24% of the time, against 9% for the plain board.
- **On natural boards and on the reward curve the tool does not pay.**
  - On the primary slice the gain is +1.8. On ARC-AGI-2 natural boards S1 is 13.6 points worse than the plain board.
  - On the curve S1 is 5.4 points worse on ARC-AGI-1. In the middle band it keeps 3 of the plain board's 17 points over voting.
  - The specialists drop a correct vote 1.4 to 4 times as often as the plain board.
- **Specialists against generalists, both with the tool:**
  - S1 ties G1(3) on natural boards and the curve, while using 5 calls instead of 6 and about 18% fewer tokens.
  - S1 beats G1(2) by 9 to 13 points everywhere in part 1, with one more call.
  - So specialization is at least as efficient as working alone with the same tool, and better under a false consensus. But the tool board as a whole does not beat the plain board where correct answers are common.
- **Smith's machine, built by a fallible worker.**
  - In the pin factory a machine is built once and works the same way every time.
  - Here every check is a new machine, written by one coder for one proposal, and a faulty one raises false alarms against good work.
  - The tool pays where false alarms cost least, a false consensus where most posted answers are wrong. It does not pay where correct answers are common.
- **Next steps (not registered; Kevin's call):**
  - a calibrated tool report that tells the deciders how reliable each verdict is (FITS strong, FAILS weak, COULD NOT VERIFY leaning wrong);
  - the repair round listed under "Not in this version".
  - Evolution with a role gene waits on a version that passes the gate.
