# A45 step 3: a bid-threshold gene under the market (offline replay). Plan fixed before any result, 27 October 2026

Question: when a firm chooses which contracts to take, can competition make firms specialize (take different contracts)
in our setup? Step 2 showed that with one institution for every puzzle the market only reweights puzzles and does not
change what selection picks. This step adds one gene the rival can affect. Offline, from logged answers; nothing spent.

## The gene and the market

- **Bid threshold** theta in {0, 0.1, ..., 1.0}. A group delivers its answer on a puzzle only if the share of its deciding
  agents backing that answer is at least theta (a voting group: the winner's votes / 10; a board: the winner's votes among
  its 5 deliberators / 5). No readable answer, no delivery. theta = 0 delivers every readable answer (the current design).
- **Payoff per puzzle**, the same rule for both firms: no delivery 0; a wrong delivery -c (c = 1, the contract's face
  value); a right delivery pays isolated 1, split 1 - q/2, exclusive 1 - q, where q is the share of the rival firm's groups
  that delivered a right answer on that puzzle that generation (random matching).

## Evolution (the registered algorithm, with the bid gene added)

- 12 groups per firm, 8 generations; keep the best 4, breed 8 by uniform crossover of two survivors; with probability 0.6
  one of six genes mutates (the bid gene as a sixth gene of the registered genome), so each gene mutates with probability
  0.1 per offspring; the four inert genes do nothing here. The control arm draws parents and elites at random.
- Ranking: the current generation's mean payoff per genotype; ties to the genotype with more history, then index.
- Fresh answers each generation. Per firm, puzzle and generation the voting groups share one pool of ten proposals,
  bootstrapped from all of that task's logged proposals (in the live design voters in a generation share their pool); a
  board group draws one of that task's logged boards. Logged pools: `scripts/a45/bid_data.py` (reproduces every row).
- Puzzles: each simulated seed draws 12 of the 158 tasks both models answered, kept for its 8 generations, the same for
  both firms.

## Variants

- **Primary:** one gene (voters only; theta evolves), c = 1, initial theta uniform over the 11 levels (standing variation,
  as the registered start draws its inert genes at random).
- Secondary, descriptive: (a) every group starts at theta = 0 (the current design); (b) c = 1/2; (c) two genes:
  institution (voting or the logged board; all start voting; flips with probability 0.1 per offspring) plus theta.

## Arms (per focal firm, Luna and Haiku)

Rival frozen (the other model's voters, theta = 0, delivering every readable answer); rival coevolving (the other model
evolving under the same rule); a second population of the focal model (coevolving). Each under isolated, split and
exclusive payoffs. The isolated arm keeps the same rival population, evolving under isolated payoffs, so overlap is
defined in both; isolated and market arms share seeds. 4,000 simulated seeds per arm.

## Measures (focal selection firm; generations 1 to 7 averaged, per seed)

- **M1** mean bid threshold.
- **M2** overlap: the mean, over the focal firm's right deliveries, of q (how often the rival also delivered right).
- Also: selection minus control threshold under isolation (can selection see the gene at all); focal market share; points
  per puzzle; for (c), board share.
- **Detectable by a live eight-seed run:** |market - isolated| >= 2 x sqrt(var_market + var_isolated) / sqrt(8),
  variances across simulated seeds (unpaired: a live run draws fresh answers in each arm). Paired values reported too.

## Stop rule (fixed now)

If in no primary arm (either focal firm; any rival mode; split or exclusive) the market moves M1 detectably, the bid
gene does not diverge under competition: the competition extension goes in the paper as a design note, not an
experiment. If M1 moves detectably in some arm, record whether M2 falls (specialization) and whether the two firms move
differently, then price a live arm for Kevin. Secondary variants are descriptive and do not decide.
