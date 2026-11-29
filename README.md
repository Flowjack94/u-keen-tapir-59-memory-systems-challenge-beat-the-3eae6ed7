# Memory Systems — Beat the Baselines on memeval

[![rank](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/Flowjack94/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/rank.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![reward](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/Flowjack94/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/reward.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)

A fast, deterministic, stdlib-only Python retriever for the
[Memory Systems Challenge](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7):
given a memory bank of beliefs and a question, return the ≤10 event ids
a careful reader would cite — or `[]` when nothing supports the question.

## How it works

1. **Eligibility first (the gold rule).** An event can be cited only when
   its owner is the requester; it is not superseded/archived, not
   resolved, not an open question, not pinned, not `user:universal`
   scope, and its scope shares a domain with the query's scope
   (scope-less events are in every scope). Everything else is removed
   before ranking — this is what separates evidence cases from
   empty-gold cases.
2. **Lexical ranking.** Per-token strongest-field evidence over
   content (BM25 with union IDF across content + names + aliases),
   canonical names (exact, then prefix, weighted by phrase coverage),
   and alias phrases (exact, then prefix). Query tokens shorter than
   3 characters never match content, so `go`/`io` noise is gone.
3. **Fuzzy matching, gated.** Damerau edit distance (transposition = 1,
   so `typsecript` finds `typescript`) over name/alias tokens only —
   distance 1 needs a query token of ≥6 characters, distance 2 needs
   ≥8, so near-miss traps like `mango` vs `mongo` never fire.
4. **Counter-signal rule.** If a query stem equals the whole
   single-token canonical name of an *ineligible* belief and no
   eligible belief names it, the answer is `[]` (e.g. a query about
   `Mara` when the only Mara belief is pinned).
5. **Place-seeking rule.** Queries about where the user lives/a city
   get a bonus for eligible events naming a move to, or a stay in, a
   known city — lexical overlap cannot see `Lisbon` in
   "Which city do I live in?".
6. **Calibrated empty threshold.** Only events scoring ≥ 1.0 are
   returned; a blank query, or a best score below the threshold,
   returns `[]`. Recency breaks ties only.

No network, no models, no randomness: deterministic output, byte-identical
across runs, ~45 ms per case (cap 900 ms).

## Measured on the 77 public dev cases

| system | hit@10 | empty_correct | weighted /100 |
|---|---|---|---|
| null | 0.000 | 1.000 | 27.0 |
| recent | 0.250 | 0.000 | 18.2 |
| bm25 | 0.727 | 0.424 | 64.5 |
| fullcontext | 0.023 | 0.000 | 1.7 |
| **this entry** | **1.000 (44/44)** | **0.939 (31/33)** | **98.4** |

Verified with the kit's own checker: 75/77 cases pass (98/100 dev
points). The two remaining cases are lexically indistinguishable from
evidence by design (a strong generic match on an empty-gold query).

## Run it

```sh
python3 main.py /input/<id>.in /output/<id>.out
# or, as the grader does: reads the single .in under /input,
# writes /output/<id>.out
python3 main.py
```

Python 3.13, standard library only. No dependencies to install.
