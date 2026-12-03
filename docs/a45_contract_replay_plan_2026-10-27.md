# A45 step 4: a contract-choice gene under the market (offline replay). Plan fixed before any result, 27 October 2026

Question: when a firm chooses which contracts to bid on, does competition make the two firms take different contracts?
Step 3 showed that a threshold on a firm's own agreement yields caution, not specialization, because agreement tracks
how easy a puzzle is for both models. This gene lets a firm choose contracts directly. Caveat fixed in advance: this
gene is about choosing markets, not about how the firm organizes; it bears only weakly on the division of labor.

## The gene and the market

- **Portfolio:** 12 bits, one per contract (the seed's 12 puzzles). A group delivers its answer on a puzzle only if its
  bit for that puzzle is on and it has a readable answer. All groups are voters (no institution gene).
- **Payoff per puzzle**, as in step 3: no delivery 0; a wrong delivery -c (c = 1); a right delivery pays 1 (isolated),
  1 - q/2 (split) or 1 - q (exclusive), q = share of the rival's groups delivering right on that puzzle that generation.

## Evolution

As in step 3 (registered algorithm: best 4 kept, 8 offspring by uniform crossover of two survivors, here per bit; with
probability 0.6 one gene mutates, chosen among the registered genome's 5 genes, inert here, and the 12 bits; a mutated
bit flips; control draws parents and elites at random; ranking on the current generation's mean payoff per genotype,
ties to more history then index). Answers: the logged pools (`scripts/a45/bid_data.py`); per firm, puzzle and generation
the voting groups share one bootstrapped pool of ten proposals. Each seed draws 12 of the 158 tasks for both firms.
4,000 simulated seeds per arm.

- **Primary:** initial bits independent, on with probability 1/2 (standing variation); c = 1.
- Secondary, descriptive: (a) every group starts bidding on every contract (the current design); (b) c = 1/2.

## Arms (per focal firm, Luna and Haiku)

Rival frozen (the other model's voters, bidding on every contract); rival coevolving (the other model); a second
population of the focal model (coevolving). Each under isolated, split and exclusive payoffs; the isolated arm keeps the
same rival population (evolving under isolated payoffs); arms share seeds.

## Measures (focal selection firm; generations 1 to 7 averaged, per seed)

- **M1** portfolio size: share of contracts the focal firm's groups bid on.
- **M2** capability overlap (primary specialization measure): over the focal firm's right deliveries, the share where
  the rival's own pool was right. Lower = the firm wins where the rival cannot.
- **M3** portfolio overlap (coevolving arms): sum over puzzles of b_F(t) b_R(t) / sum of b_F(t), b = share of a firm's
  groups bidding on t. Lower = the firms bid on different contracts.
- Also: delivery overlap (step 3's M2), market share, net points per puzzle, selection minus control portfolio size, and
  a static ceiling: the payoff-maximizing portfolio over the 158 tasks against a frozen rival, and its M2.
- **Detectable:** |market - isolated| >= 2 x the paired eight-seed SD. Paired is decisive here because in a voters-only
  design a voter's answer does not depend on the genome, so a live run can share every answer across arms (noted in step
  3). The unpaired value is reported too.

## Stop rule (fixed now)

If in no primary arm (either focal firm; any rival mode; split or exclusive) the market lowers M2, or in a coevolving arm
M3, by a detectable margin, competition goes in the paper as a design note, not an experiment. If it does, record which
rule and rival, the move against the static ceiling, and whether the firms partition contracts (M3); then price a live
arm for Kevin.
