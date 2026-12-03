# A12: the GPT-6 Luna reward curve at 25 agents per group, compared with 10 (2026-09-25)

Exploratory measurement. Kevin asked for the 25-agent reward curve. The balance covered the 64 hill-region candidate tasks (Luna 6 solo rate .05 to .50: 25 hard ARC-AGI-1, 12 mid ARC-AGI-1, 27 ARC-AGI-2), three shared pools each; the remaining 94 tasks of the 10-agent curve (mostly never solved or easy) were not run.

**Compute interpretation (clarified 2026-09-27).** A12 matches 25 model calls
and their per-call completion cap, not a total prompt-plus-completion token
allowance. Its local summaries do not retain usage by arm. These historical
results remain exploratory. The separate [token confirmation implementation](token_confirmation.md)
can audit original call logs and run a prospectively frozen comparison; it has
not produced new benchmark results and does not retroactively change A12.
The historical wrapper also discarded token-count provenance and internal API
attempt counts, so logged totals alone cannot certify complete billed usage.

**Selection check (added 2026-09-27; details in [a12_token_audit_2026-09-27.md](a12_token_audit_2026-09-27.md)).**
The 10-agent side of the middle-group table below uses the three curve pools that selected these 64 tasks, and
the 10-agent hard-tail values come from the pools that classified those tasks as hard. On the independent 10-agent
confirmation pools, the middle-group premium at 10 agents is +.13 on ARC-AGI-1 (not +.15) and +.085 on ARC-AGI-2
(not +.17), and ARC-AGI-2 voting goes .485 to .543 (not .40 to .54). So on ARC-AGI-2 the premium is flat from 10
to 25 agents on these tasks, not shrinking, and the "opposite directions" bullet does not hold for this group. On the
hard tail, fresh 10-agent pools (a registered follow-up, section 6 of the same document) put the best board at .069
and voting at .028 on ARC-AGI-1 (premium +.042, not +.00), and at .073 and .031 on ARC-AGI-2 (premium +.042, not
+.02). The premium's growth from 10 to 25 agents there is +.056 [−.056, +.181] on ARC-AGI-1 and +.010 [.000, +.031]
on ARC-AGI-2; neither interval excludes zero. All-task numbers, every 25-agent value and the within-25 hard-tail
comparison are unaffected. Token use (same document): the board uses about 1.15 times voting's tokens at 10 agents
and 1.4 times at 25, all of it input.

## Design

`scripts/a12/curve_n.py`, arm for arm the 10-agent curve (A10) with every count scaled: voting among 25; the four half boards as 13 propose and 12 deliberate (read all, read two, verify first, reasons and confidence); 20 propose and 5 deliberate for 8+2; 12-agent no-peer and grid-only controls. At `--agents 10` the script reproduces A10's arms and 42 calls per pool. Comparison `scripts/a12/compare_10_25.py`, written and fake-tested before any 25-agent result: the same tasks, the A10 curve's three pools for the 10-agent side, a common difficulty axis (each task's solo rate from the A10 atlas), task-clustered bootstrap intervals. 19,584 calls, no failures after retry, $69.02 by the account balance.

## Results (candidate tasks; premium = arm minus voting of the same size)

| | ARC-AGI-1, 37 tasks | ARC-AGI-2, 27 tasks |
| --- | --- | --- |
| Voting, 10 → 25 | .47 → .45 | .40 → .54 |
| Best board (reasons and confidence, deliberators decide), 10 → 25 | .62 → .67 | .57 → .64 |
| Its premium, 10 → 25 | +.15 → **+.22** [+.08, +.35] | +.17 → **+.10** [−.05, +.23] |
| Grid board premium, 10 → 25 | +.07 → +.18 | +.14 → +.06 |
| 80/20 board (8+2 → 20+5), 10 → 25 | −.06 → +.17 | −.05 → −.04 |
| No-peer second look, 25 | +.00 | +.03 |

- **The institution still pays at 25 agents,** and the best structure is unchanged: 13 propose, 12 deliberate, every deliberator reads every proposal, proposals carry reasons and confidence, and the deliberators decide (letting the 13 proposers vote as well lowers accuracy on ARC-AGI-1, .67 to .61).
- **Group size moves the premium in opposite directions on the two benchmarks.** On ARC-AGI-1, voting does not improve at all with 15 more voters, while every board improves, so the board's premium grows. On ARC-AGI-2, voting gains 14 points and the board's premium shrinks toward zero.
- **Why (diagnostic, from the 25-agent proposals).** Among pools with at least one correct proposal, a single wrong answer ties or beats the correct one in 54 percent of ARC-AGI-1 pools and 41 percent of ARC-AGI-2 pools; the most common wrong answer takes 33 and 22 percent of wrong answers respectively. Where wrong answers cluster, more voters reinforce the trap and only recognition helps; where they scatter, a correct minority becomes a plurality as the group grows. The value of the institution at scale depends on how the model's errors correlate, not only on task difficulty.
- **The 80/20 structure** fails at 10 agents (two deliberators are too few) and works at 25 on ARC-AGI-1 (five deliberators), so the reward landscape over structures itself changes with group size.
- The second look without peers adds nothing at 25; the gain comes from reading the proposals.

Data: `docs/a12_data/` (run summaries, per-pool rows, comparison output).

## Full curve (added 2026-09-25 after the remaining 94 tasks ran; nothing above was changed)

Kevin topped up and asked for the full 158-task curve. The remaining tasks (49 with solo rate below .05, 45 easy) ran with the same script and arms, seeds 112004 to 112006; 28,764 calls, no failures, $91.99 by the account balance (A12 total $161.01). Comparison over all 158 tasks, same three-pool design at both sizes; a separate block for the hard tail (solo rate below .05) was added to the comparison script before these runs.

Premium of the best board (reasons and confidence, deliberators decide) over voting of the same size:

| Band (Luna 6 solo rate) | ARC-AGI-1, 10 → 25 | ARC-AGI-2, 10 → 25 |
| --- | --- | --- |
| Hard tail, below .05 | +.04 → +.10 [.00, +.21] (24 tasks; board .07 → .17, voting .03 → .07). The 10-agent side is from fresh pools (revised 2026-09-27); first reported as +.00 (board .04, voting .04) from the pools that classified the tasks | +.04 → +.05 [+.01, +.10] (32 tasks; board .07 → .08). Fresh 10-agent pools; first reported as +.02 (board .03) |
| .00 to .10 | +.03 → +.12 (27) | +.10 → +.09 (39) |
| .10 to .30 | +.18 → +.28 (19) | +.11 → +.06 (6) |
| .30 to .50 | +.15 → +.15 (11) | +.05 → .00 (7) |
| above .50 | +.01 → +.01 (42) | .00 → .00 (7) |
| All tasks | +.06 → **+.11** [+.05, +.17] (99) | +.09 → +.06 [−.01, +.14] (59) |

**Reading** (revised 2026-09-27, after fresh 10-agent pools on the hard tail; section 6 of [a12_token_audit_2026-09-27.md](a12_token_audit_2026-09-27.md)).
- The first version of this paragraph said the region where the institution pays extends, at 25 agents, into problems a single agent almost never solves. That rested on 10-agent values from the pools that classified these tasks as hard, and it does not hold on fresh pools.
- At 25 agents the best board is ahead of voting on ARC-AGI-1's hard tail: it solves 17 percent of the tasks, against 7 percent for 25-agent voting (+.10 [.00, +.21]).
- But a 10-agent board on fresh pools already solves 7 percent there, against 3 percent for 10-agent voting. So the premium grows by only +.06 [−.06, +.18] from 10 to 25 agents.
- On ARC-AGI-2 the premium is about +.04 to +.05 at both sizes.
- On easy tasks both sizes sit at the ceiling.
- Over all 158 tasks the premium roughly doubles on ARC-AGI-1 and shrinks slightly on ARC-AGI-2. Neither change's interval excludes zero: +.05 [−.01, +.10] and −.02 [−.09, +.04].
- Three pools per task; intervals are wide.

## Correction to the error-clustering diagnostic (added 2026-09-26; exploratory)

The benchmark-level diagnostic above (a single wrong answer ties or beats the correct one in 54 percent of ARC-AGI-1 pools against 41 percent of ARC-AGI-2 pools; top wrong answer 33 against 22 percent of wrong answers) was computed on the 64 hill-region tasks only, and it does not hold as a benchmark contrast. Recomputed on all 158 tasks (`scripts/a12/error_clustering.py`, `docs/a12_data/error_clustering.json`), the "trapped" share reverses (ARC-AGI-1 .30, ARC-AGI-2 .39), because it also depends on how rare the correct answer is. Within difficulty bands the two benchmarks differ little and not consistently. The ARC-AGI-1 against ARC-AGI-2 contrast therefore mixes clustering with differences in task difficulty and should not be presented as the mechanism.

A task-level test is cleaner (`scripts/a12/clustering_vs_gain.py`, `docs/a12_data/clustering_vs_gain.json`, post hoc): across the 53 hill-region tasks (solo .05 to .50), tasks whose wrong answers cluster more gain more from moving from 10 to 25 agents (Spearman +.23; partial on difficulty +.30, permutation p = .03), in both benchmarks (+.32 on ARC-AGI-1, +.24 on ARC-AGI-2). Across all 156 tasks the association is weak (+.13, p = .11), since most easy tasks gain nothing. Reading: clustered errors plausibly explain which tasks gain from scale, as moderate post hoc evidence; the benchmark-level opposite slopes remain an observation.
