# A7 design note: starting from no communication (not registered, not launched)

Written 2026-09-23 for Kevin and for Fable's review. The plan was A6's cells (HILL-12, NO-REWARD-12) with every generation-0 group a pure voter, to test whether communication evolves where it pays and not where it does not. Before writing a pre-registration I simulated the design offline with the runner's own ranking, constructor, seed derivation and genotype keys, and a fitness surrogate built from the A6 evidence atlas (per-task voting accuracy and shrunk hill height scaling the gene model fitted on HILL evolution data). Scripts: `scripts/a7/sim_a7*.py`. The simulation says the design, as planned, cannot answer the question. Nothing was launched and no money was spent.

## What was built

`initial_population(seed, population, start="voters")` and the runner flag `--initial voters`: every generation-0 member is a pure-voting group whose inert genes are random, so a mutation that turns on deliberation lands on a random board, not the hand-written one. The default path is unchanged (a fake run with the default start reproduces the pre-change fake run byte for byte; 30 tests pass).

## What the simulation shows

1. **With the runner as is, communication is adopted whether or not it pays.** Selection-arm share of deliberating groups rises from 0 to about 0.94 by generation 7 in BOTH cells, and identically on a flat landscape. Two causes, both existing properties of the machinery:
   - The ranking puts one member of each distinct genotype first. All pure voters collapse to one canonical genotype, so voting can hold at most one of the four elite slots, and every new board genotype gets an elite slot while fewer than four distinct genotypes exist.
   - Five of the six proposer alleles are boards, so mutation alone pushes a voting population toward boards: the random-parent control goes from 0 to about 0.40 by generation 7.
2. **The adoption contrast has almost no power.** HILL minus NO-REWARD in the selection arm's deliberating share: power 0.13 at two seeds, 0.11 at four.
3. **The accuracy-gap contrast has power (0.88 at the measured hill, 0.77 at half) but does not isolate selection's response to reward.** Selection adopts boards in both cells for the reasons above; on HILL tasks boards pay, so the selected population scores higher there. A reward-blind selection rule with the same diversity preference would produce the same gap.
4. **Fixes, and what they buy.** Ranking every member by its genotype's pooled accuracy (no distinct-first rule), plus a comparison cell where boards hurt (REVERSED-8 from the atlas, shrunk hill about -0.08), gives power about 0.71 at four seeds at the measured reward and 0.33 at half; about 0.50 at two seeds. Both are changes: the ranking rule is core runner behaviour (Alejandro's code; Kevin's rule against core changes applies), and REVERSED-8 is not difficulty-matched (voting accuracy about 0.8 against 0.2 on HILL).

## Reading

In this genome communication is the mutational default and the ranking rule favours diversity, so "starting from no communication, communication evolved" would be true but would not show that selection responded to the reward; a referee would attribute it to drift and the ranking rule, correctly. The same ranking bias against pure voting exists in A3, A4 and A6 (offline: selection drops voting from .22 to .04 on a flat landscape), which is why A6's registered endpoint used the accuracy contrast between two reward conditions with identical starts rather than adoption.

## Options

- **A. Do not run A7.** Treat A6 as the Luna answer (selection leans toward the reward; it does not converge on the rewarded fine structure at this resolution) and put the money into the DeepSeek side, where the board premium is broad and large (+19 to +41 on the first 30 recognition-sweep tasks).
- **B. Run a fixed A7** with a fitness-only ranking flag (default unchanged), HILL versus REVERSED, four seeds per cell: about eight runs, roughly $250 to $320, power about 0.7 if the reward is as measured. Needs Kevin's and probably Alejandro's agreement to the ranking option.
- **C. Change the genome** so that talking and not talking are balanced under mutation (for example a binary talk gene). A larger change; it is what a clean "communication evolves where it pays" experiment would need.
