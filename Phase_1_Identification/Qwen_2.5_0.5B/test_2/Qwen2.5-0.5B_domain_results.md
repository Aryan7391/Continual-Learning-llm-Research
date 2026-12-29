# Qwen2.5-0.5B: which parts matter for which domain (28 Dec 2026)

## Method
- Twin prompt pairs: names 4, maths 5, logic 5, grammar 4, facts 4
- Activation patching (heads and MLP layers), then switch-off with mean ablation at the last position
- Mean taken over all the pair prompts

## Switch-off results (% of normal logit difference left)
| Muted | names | maths | logic | grammar | facts |
|---|---|---|---|---|---|
| head 20.9 | 68 | 100 | 78 | 101 | 103 |
| 20.9 + 14.3 | 38 | 99 | 50 | 101 | 103 |
| head 16.8 | 99 | 63 | 94 | 100 | 98 |
| 16.8 + 16.7 | 95 | 47 | 88 | 100 | 98 |
| MLP 20 | 96 | 36 | 97 | 82 | 92 |
| MLP 16 | 83 | 60 | 93 | 87 | 102 |
| head 19.4 | 96 | 100 | 101 | 61 | 101 |
| 21.6 + 21.1 | 103 | 100 | 98 | 100 | 69 |
| random head (avg of 5) | 100 | 100 | 100 | 101 | 100 |

## Reading
- Fairly specific on these prompts: 16.8 + 16.7 (maths), 19.4 (grammar), 21.6 + 21.1 (facts)
- 20.9 + 14.3 affect names and logic. Hypothesis: they pick a word from the prompt
- MLP 16 and MLP 20 affect more than one domain
- Most answers stay correct after muting, so other parts also contribute

## Top-8 sets per domain (last position, chosen by patching score)
| Domain | Parts in layer order | Recovered | Left if muted | Random 8: recovered / left |
|---|---|---|---|---|
| names | 14.3, MLP15, MLP16, 19.11, 20.9, 20.12, MLP22, 23.9 | 83% | 17% | 3% / 100% |
| maths | 16.8, 16.7, MLP16-21 | 100% | 2% | 8% / 59% |
| logic | 14.3, MLP15, 16.7, MLP18, MLP19, 20.9, MLP21, MLP22 | 78% | 26% | -9% / 79% |
| grammar | MLP16, 19.4, 19.0, MLP19, 20.13, MLP20, MLP21, MLP22 | 88% | 22% | -5% / 96% |
| facts | 20.2, 20.5, 20.6, MLP20, 21.6, 21.1, MLP21, MLP22 | 85% | 29% | -6% / 98% |

- MLP 20 + head 16.8 alone recover 93% for maths
- Random sets were matched for number of heads and MLPs (5 draws each)
- Layer order does not show that one part passes information to the next

## Fresh-prompt test (29 Dec 2026, maths and facts only)
Same 8 parts as above, not re-picked. Pass mark set before running: recovered above 70%, left if muted below 40%, random far weaker.

| Domain | Pairs | Recovered | Left if muted | Random 8: recovered / left |
|---|---|---|---|---|
| maths | 19 of 20 | 97% | 5% | 7% / 76% |
| facts | 15 of 20 | 78% | 26% | 1% / 89% |

- Both passed
- Maths filter: right answer is the model's top word on both prompts
- Facts filter was changed after the first run (only 1 pair survived the top-word rule): right answer must beat the twin's answer by 2 or more in logits, on both sides. Parts and pass mark unchanged
- Colour pairs were all dropped from facts
- Mean for muting taken from the new maths and facts prompts only

## Path patching (29 Dec 2026, maths and facts)
Direct links between the 8 parts, last position only, on the fresh pairs. Rule set before running: a link counts if it recovers 5% or more. Sanity error 0.0.

| Domain | Links >= 5% | Random parts >= 5% |
|---|---|---|
| maths | 14 of 35 | 1 of 36 (strongest 15%) |
| facts | 4 of 32 | 0 of 36 (strongest 1%) |

- maths, to the answer: MLP20 61%, MLP21 22%, MLP19 19%
- maths, between parts: 16.8->MLP16 18%, MLP18->MLP20 18%, MLP18->MLP19 14%, MLP19->MLP20 14%, MLP17->MLP18 10%, 16.8->MLP17 9%, MLP20->MLP21 8%, MLP16->MLP18 7%, MLP17->MLP19 6%, MLP16->MLP17 6%, MLP17->MLP20 5%
- facts, to the answer only: 21.6 32%, MLP21 16%, 21.1 11%, MLP20 6%
- Reading: maths parts pass information along a connected chain; facts parts mostly write to the answer side by side
- Heads 16.7, 20.2, 20.5, 20.6 and MLP22 have no direct link at or above 5%

## Conclusion (29 Dec 2026)
In Qwen2.5-0.5B, a few parts strongly drive maths and simple facts, and they work in different ways.
- Held on new prompts, with random parts doing far worse
- Maths: mostly a chain, with MLP20 as the key station
- Facts: mostly parts working side by side

Not proven yet: where a single fact is stored, that knowledge can be added without forgetting, or that this holds for bigger models or other jobs.

Next question: can these parts be changed safely?

## Conclusions (preliminary)
1. The patching method used on GPT-2 small also finds influential parts in Qwen2.5-0.5B
2. In each domain, 8 parts (of 336 heads and 24 MLPs) carry most of the answer on these prompts
3. Domains rely on partly different parts: head 16.8 (maths), head 19.4 (grammar), heads 21.6 and 21.1 (facts)
4. Some parts are shared: heads 20.9 and 14.3 (names and logic), several MLPs in layers 15-22
5. For continual learning (hypothesis): domain-specific heads are candidates to target; editing shared MLPs risks damaging other skills

### Not shown yet
- That knowledge is stored in these parts
- That names, logic or grammar results hold on new prompts
- That any result holds on larger sets or other models
- Links through parts outside the 8, or at earlier word positions
- That any domain has its own separate circuit
- That editing these parts adds knowledge without forgetting

## Limits
- In the 28 Dec tables, the same prompts were used to find and to test the parts
- Parts were picked from only 4 to 5 pairs per domain

## Next
1. Compare inside each job: add vs subtract, capitals vs languages
2. One-fact-breaks test
3. Fresh prompts for names, logic and grammar
