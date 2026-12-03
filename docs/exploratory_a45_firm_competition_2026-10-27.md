# A45: two firms in one market, scoped offline (2026-10-27; descriptive, no calls)

Kaveh's extension, from Kevin's conversation with him on 27 October: the evolution so far selects how one kind of firm
organizes, against a fitness rule we write; put two firms in one market (a Luna factory and a Haiku factory) and the
rival writes part of the fitness. Nothing here was registered, and nothing was spent.

**The market rule.** Each puzzle is a contract worth 1 point, split among the firms that solve it (*split*). Random
matching: each group meets a randomly drawn group of the rival firm, so a right answer on puzzle t pays 1 - q(t)/2, where
q(t) is the share of the rival's groups right on t that generation. A stricter variant, *exclusive*: a contract pays only
when the rival fails it, 1 - q(t) (identical products, so a tie competes the payoff away). The same rule for both firms;
no prices or token counts; equal agents and calls per group.

## Step 1: is there a market for two firms? (`scripts/a45/market_count.py`, `docs/a45_data/market_count.json`)

The 158 ARC tasks both models answered at 10 agents, from each model's task atlas (the rates its registered evolution was
simulated from). A firm "solves" a task if it is right on at least half its pools.

| Firms | Both solve | Only Luna | Only Haiku | Neither | Points, Luna : Haiku (Luna's share) |
| --- | --- | --- | --- | --- | --- |
| Voting | 60 | 11 | 20 | 67 | 44.1 : 50.0 (47%) |
| Reasons-and-confidence board | 68 | 18 | 16 | 56 | 50.4 : 51.6 (49%) |

- Both firms have contracts of their own (11 to 20 tasks each), so neither is excluded by construction.
- Voters against voters, Haiku takes the larger share. With boards the market is about even: Luna's board gains more.
- Check on the three curve pools per task that A38 used (`market_count_curve_pools.json`): voting 59 / 12 / 21 / 66,
  board 65 / 19 / 21 / 53; the same picture.

## Step 2: does the market change what selection picks? (`scripts/a45/market_replay.py`, `docs/a45_data/market_replay.json`)

The registered evolutions' simulator (A30's `sim_stage2.py`, itself A11's), with one change: the payoff of a right
answer. The isolated arm reproduces the registered simulator exactly (identical runs on spot-checked seeds; Luna's D
threshold .1458 and power .892, Haiku's .1726 and .174, as in `docs/a30_data/sim_stage2*.json`). Each firm on its own
registered cells (HILL-12, NO-REWARD-12); rival frozen (stays voters, its logged rates), coevolving, or a second
population of the same model. 4,000 simulated seeds per arm; each arm gets its own null. D = HILL minus NO-REWARD of
(selection minus control share of boards, generations 1 to 7). "Change" is paired by seed against isolation.

| Focal firm, arm | D | Change (se) | Eight-seed test: power | Final board share HILL / NO-REWARD | Focal market share HILL / NO-REWARD |
| --- | --- | --- | --- | --- | --- |
| Luna, isolated | .267 | | .89 | .90 / .47 | |
| Luna, split, Haiku frozen | .243 | −.024 (.003) | .82 | .91 / .53 | .38 / .46 |
| Luna, split, Haiku coevolving | .223 | −.044 (.003) | .80 | .92 / .60 | .38 / .45 |
| Luna, split, second Luna | .228 | −.039 (.003) | .80 | .94 / .61 | .50 / .50 |
| Luna, exclusive, Haiku frozen | .218 | −.049 (.005) | .75 | .75 / .36 | .31 / .42 |
| Luna, exclusive, Haiku coevolving | .179 | −.088 (.005) | .68 | .81 / .51 | .31 / .42 |
| Luna, exclusive, second Luna | .249 | −.018 (.004) | .81 | .92 / .54 | .50 / .50 |
| Haiku, isolated | .088 | | .17 | .58 / .42 | |
| Haiku, split, Luna frozen | .100 | +.012 (.003) | .13 | .66 / .47 | .43 / .53 |
| Haiku, split, Luna coevolving | .096 | +.008 (.003) | .16 | .72 / .55 | .42 / .51 |
| Haiku, split, second Haiku | .096 | +.009 (.003) | .20 | .72 / .55 | .50 / .50 |
| Haiku, exclusive, Luna frozen | .128 | +.040 (.005) | .17 | .53 / .27 | .41 / .54 |
| Haiku, exclusive, Luna coevolving | .108 | +.020 (.005) | .14 | .64 / .44 | .39 / .53 |
| Haiku, exclusive, second Haiku | .117 | +.030 (.005) | .19 | .67 / .45 | .50 / .50 |

**Reading.**
- **The market does not change what selection picks.** Luna's board still takes over HILL in every arm (final share .75
  to .94). The market moves D by .01 to .09, against an eight-seed standard deviation of the paired difference of .06 to
  .11: a live eight-seed run could not tell the market from isolation. The stop rule set in the idea note ("if both
  replays pick the same institutions, a live run would likely repeat the isolated result") applies.
- **Why, structurally.** The genome sets one institution for every puzzle. A market can only change what each puzzle is
  worth (from half to full under the split rule), not give a firm anything new to choose.
- **Each firm is weak where it learned to deliberate.** On its own HILL cell Luna takes 38% of the points against Haiku
  (Haiku's voters solve 6 of those 12 puzzles nearly always); Haiku takes 42 to 43% on its HILL cell. HILL tasks are where
  a firm's board pays, which is where the firm is middling alone, and the rival is often strong there.

## Prices (from the registered runs' token counts; nothing authorized)

- **Small step as designed** (one seed, both cells, Luna against frozen Haiku, split rule): about $13 at Luna's flex
  prices ($0.05 / $0.25 per million tokens; A11's 16 runs used 458 M input and 330 M output tokens, $105 at those prices),
  3 to 4 hours. With Haiku coevolving: two Haiku runs more, about $34 at batch prices (A30's 16 runs cost $271.89), so
  about $47, and Haiku's batch waves can take hours to a day.
- **Full run as designed:** about $105 with Haiku frozen; about $380 with Haiku coevolving; about $210 for Luna against
  Luna.
- **What the small step would retire:** nothing about the hypothesis. It would check the plumbing and give a first live
  market share; by the replay, one seed's D varies by ±.25 while the predicted change is under .09.

## What would make competition bite

Give each firm a choice the rival affects: which contracts to take. One gene, a bid threshold: the firm delivers only
when its agents' agreement on the answer clears its threshold, and a wrong delivery costs the contract's value (otherwise
taking every contract is always best). A firm could then specialize on its own contracts. The call logs of A10's and
A30's curves hold every proposal with its grid and stated confidence, so this can be replayed offline before anything is
spent. Whether a penalty for wrong delivery counts as a price under Alejandro's rule is his call.

## Step 3: a bid-threshold gene (`scripts/a45/bid_replay.py`, `docs/a45_data/bid_replay.json`; plan fixed first: `docs/a45_bid_replay_plan_2026-10-27.md`, commit 15c5fc4)

The gene: a group delivers its answer only when the share of its deciding agents backing it reaches its threshold; a
wrong delivery costs the contract (c = 1). Answers come from the logged pools themselves (`scripts/a45/bid_data.py`:
1,114 Luna and 864 Haiku ten-agent pools on the 158 shared tasks; plurality over them reproduces every logged voting and
board row). Each simulated seed draws 12 of the 158 tasks for both firms; 4,000 seeds per arm.

**Primary arms** (voters only; theta evolves). "Change" = market minus isolated, on the focal firm's mean threshold over
generations 1 to 7. Bar = 2 x the unpaired eight-seed SD (the plan's criterion).

| Focal, rival | Rule | Threshold change (bar) | Rival's threshold change | Overlap change (rival's deliveries) | Overlap change (rival capable) | Focal deliveries, market share |
| --- | --- | --- | --- | --- | --- | --- |
| Luna, frozen Haiku | split | +.064 (.150) | | +.006 | +.006 | 35%, .30 |
| Luna, frozen Haiku | exclusive | **+.197 (.155), detectable** | | +.013 | +.013 | 25%, .11 |
| Luna, Haiku coevolving | split | +.044 (.149) | +.043 | −.023 | +.004 | 37%, .45 |
| Luna, Haiku coevolving | exclusive | +.120 (.157) | +.079 | −.045 | +.009 | 31%, .39 |
| Luna, second Luna | split | +.041 (.149) | +.042 | −.024 | +.005 | 38%, .50 |
| Luna, second Luna | exclusive | +.103 (.156) | +.112 | −.086 | +.010 | 33%, .51 |
| Haiku, frozen Luna | split | +.062 (.160) | | +.011 | +.011 | 43%, .38 |
| Haiku, frozen Luna | exclusive | +.145 (.156) | | +.029 | +.029 | 35%, .21 |
| Haiku, Luna coevolving | split | +.041 (.161) | +.046 | −.027 | +.007 | 45%, .55 |
| Haiku, Luna coevolving | exclusive | +.077 (.163) | +.126 | −.095 | +.013 | 42%, .61 |
| Haiku, second Haiku | split | +.057 (.159) | +.059 | −.029 | +.005 | 44%, .50 |
| Haiku, second Haiku | exclusive | +.119 (.157) | +.124 | −.078 | +.009 | 38%, .51 |

Isolated: Luna's threshold .53 (delivering on 41% of puzzles), Haiku's .62 (49%); selection minus control .035 and .125
(Luna's population starts at its optimum on average; from an all-zero start selection lifts it by .19, so selection sees
the gene). The payoff-maximizing fixed threshold over the 158 tasks moves with the market: Luna .5 (isolated), .6
(split), .8 (exclusive); Haiku .6, .7, 1.0. Under the exclusive rule against a frozen rival almost nothing is left to
earn (Luna's best expected payoff is under .01 per puzzle).

**Reading.**
- **By the plan's rule the stop rule does not fire:** in one arm (Luna against a frozen Haiku, exclusive rule) the market
  moves the threshold by more than an eight-seed comparison could miss. With the paired criterion (a live voters-only run
  can share its answers across arms, because a voter's answer does not depend on the gene; the plan's reason for the
  unpaired criterion does not hold here) all six exclusive arms clear and no split arm does.
- **What moves is caution, not specialization.** Firms bid on fewer puzzles; they do not move to different ones. No
  overlap measure moves detectably in any arm, under either criterion. Where the focal firm wins, the rival's own pool
  was right slightly more often under the market (+.004 to +.029, every arm). Overlap counted on the rival's actual
  deliveries falls in the coevolving arms (−.02 to −.10) only because the rival also bids less.
- **The two firms move together**, in the same direction and by similar amounts; a second population of the same model
  moves exactly as the focal one does.
- **Why.** The gene reads a firm's own agreement, which measures how easy a puzzle is for that firm, and puzzles easy for
  one model are mostly easy for the other (voting firms: 60 shared puzzles against 11 and 20 of their own). Raising the
  bar sheds the marginal puzzles first, which are where the rival is weakest, and keeps the easy shared ones.
- **Secondary variants agree** (all groups starting at theta = 0; c = 1/2; institution plus threshold). With the
  institution gene, the market does not raise deliberation: board share drifts down under the exclusive rule (−.03 to
  −.14), never detectably.

**A live arm, priced as the plan requires (not recommended).** For voters only, a live run would draw fresh voting pools
and apply the gene; it would retire only the resampling approximation (bootstrapped pools match the logged voting rates
to within .03 per task on average). Luna against a frozen Haiku replayed from logs: 960 Luna calls per seed (8
generations x 12 puzzles x 10 proposals, shared by every arm), about $14 for eight seeds at flex prices (mean 4,746 input
and 6,210 output tokens per proposal call). With Haiku coevolving, about $20 more at batch prices, plus batch turnaround.

## Step 4: a contract-choice gene (`scripts/a45/contract_replay.py`, `docs/a45_data/contract_replay.json`; plan fixed first: `docs/a45_contract_replay_plan_2026-10-27.md`, commit f6df6e8)

The gene: 12 bits, one per contract; a group delivers on a puzzle only if its bit is on; a wrong delivery costs the
contract (c = 1). Voters only, the logged pools, 12 of the 158 tasks per seed, 4,000 seeds per arm. Bars are 2 x the
paired eight-seed SD (the plan's criterion; voters' answers do not depend on the genome, so a live run can share them
across arms).

**Primary arms, change from isolation.** M1 = share of contracts bid on; M2 = among the focal firm's right deliveries,
the share where the rival's own pool was also right; M3 = the rival's bid share on the contracts the focal firm bids on.
"Alignment" (added after the 100-seed test, descriptive) = M3 / the rival's overall bid share: 1 means the two portfolios
are unrelated, below 1 that the firms bid on different contracts.

| Focal, rival | Rule | M1 size (bar) | M2 capability overlap (bar) | M3 portfolio overlap (bar) | Alignment, isolated to market (bar on change) | Rival's size change |
| --- | --- | --- | --- | --- | --- | --- |
| Luna, frozen Haiku | split | −.051 (.052) | −.013 (.042) | | | |
| Luna, frozen Haiku | exclusive | **−.137 (.075)** | −.055 (.076) | | | |
| Luna, Haiku coevolving | split | −.033 (.046) | −.009 (.038) | −.051 (.077) | 1.25 to 1.21 (.144) | −.030 |
| Luna, Haiku coevolving | exclusive | **−.069 (.059)** | −.023 (.048) | **−.140 (.097)** | 1.25 to 1.09 (.182) | −.063 |
| Luna, second Luna | split | −.034 (.048) | −.001 (.026) | −.049 (.076) | 1.36 to 1.35 (.157) | −.034 |
| Luna, second Luna | exclusive | **−.074 (.059)** | −.004 (.034) | **−.140 (.099)** | 1.36 to 1.23 (.210) | −.070 |
| Haiku, frozen Luna | split | −.046 (.051) | −.018 (.041) | | | |
| Haiku, frozen Luna | exclusive | **−.128 (.072)** | −.064 (.072) | | | |
| Haiku, Luna coevolving | split | −.029 (.045) | −.011 (.035) | −.051 (.072) | 1.25 to 1.21 (.142) | −.031 |
| Haiku, Luna coevolving | exclusive | **−.062 (.055)** | −.028 (.047) | **−.139 (.092)** | 1.25 to 1.09 (.178) | −.066 |
| Haiku, second Haiku | split | −.037 (.046) | −.000 (.018) | −.041 (.073) | 1.35 to 1.37 (.132) | −.036 |
| Haiku, second Haiku | exclusive | **−.084 (.058)** | −.002 (.023) | **−.151 (.098)** | 1.35 to 1.24 (.186) | −.083 |

Static ceiling (the payoff-maximizing portfolio over the 158 tasks against a frozen rival): under the exclusive rule,
perfect play would cut Luna's capability overlap from .84 to .57 and Haiku's from .74 to .64; selection gets about a fifth
of that for Luna (−.055) and about two thirds for Haiku (−.064). Under the split rule perfect play barely moves it (.84
and .74 both ways), because a shared contract still pays half.

**Reading.**
- **By the plan's rule the stop rule does not fire:** under the exclusive rule, portfolio overlap (M3) falls by more than
  the bar in all four coevolving arms (−.14 to −.15), both models and the same-model pairs alike.
- **But about half of that fall is the rival bidding less**, not the firms bidding on different contracts (on a log
  scale, the rival's lower bid share accounts for half to three fifths of it). The rest is the firms' portfolios becoming
  less aligned: from 1.25 to 1.09 (Luna and Haiku) and 1.36 to 1.23 (same model), never detectably and never below 1.
  The firms still bid on the same contracts more often than chance; competition only weakens that.
- **Under the split rule, nothing moves detectably**, and none of the capability measures (M2) moves detectably in any
  primary arm.
- **From the current design nothing evolves.** With every group starting by bidding on every contract (secondary (a)),
  portfolios stay at .85 in every arm: a mutation flips one bit, too rarely to prune 12 contracts in 8 generations.
- **With c = 1/2** (secondary (b)) the picture is the same; capability overlap clears its bar in one arm (Haiku against a
  frozen Luna, exclusive rule: −.077 against .071).
- **What a live run would add.** In a voters-only design the agents answer blind, so the market never changes what they
  do; the bidding layer is computation on their answers. A live run would only redraw the answers the replay already
  resamples. Price, as the plan requires: about $14 per eight seeds for each Luna firm's fresh pools at flex prices
  (about $28 for Luna against Luna), about $20 for a Haiku firm at batch prices. Not recommended.

**Where A45 stands (steps 2 to 4).** With one institution for every puzzle, a market only reweights puzzles. A bid gene on
a firm's own agreement makes firms cautious, not specialized. A gene that picks contracts directly makes the two firms'
portfolios less aligned under winner-take-all, without partitioning the market, and selection reaches only part of what
perfect play would. With an institution gene added (step 3), competition does not raise deliberation. In our setup,
competition between firms does not change how a firm organizes.
