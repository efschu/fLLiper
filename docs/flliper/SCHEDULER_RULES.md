# When a prompt is read where: the rules of the P/D scheduler

[← Features](features.md)

The server can hold two layouts of one model on the same cards: group P reads long prompts, group D writes answers and reads
short prompts. A change from one to the other is a flip. It takes about a second in which nothing is computed, so it has to
be worth it. These rules decide when one happens. The code cites them by their numbers (R1 to R11).

## Terms

| Term | Meaning |
|---|---|
| **X** | The longest prompt D reads itself, at the request's depth in the cache. It comes from measured curves (`--x-mode curve`) and is never a fixed value. |
| **u** | The tokens of a request that have to be computed, so its prompt without what the cache holds. |
| **half X** | `FLLIPER_PDFLIP_HALF_X_FRAC` times X, 0.5 unless set. |
| **T_half** | `FLLIPER_PDFLIP_HALF_FLIP_S`, 1.5 seconds unless set: half of what a flip there and back takes. |
| **set** | The half and big requests collected since the set was opened. |
| **S** | The sum of u over the set. |

A request gets its class when it arrives: **short** (u below half X), **half** (from half X up to X), **big** (X and more).

## Rules

| Rule | What it says |
|---|---|
| **R1** | The sum decides. A flip depends on S against X, never on one request alone. |
| **R1a** | A flip takes everything along. Once it is decided, P reads every prompt that waits, short ones as well. |
| **R1u** | S counts what is computed anew. A beginning that several requests share and that is not in the cache yet counts once. |
| **R2** | A short request is read on D at once, also while a set is being collected. It never causes a flip. |
| **R2a** | Every request has its own X. S is held against the smallest X of the set. |
| **R2z** | Twins: a request that shares its beginning with one that is being read waits for that pass and takes the result from the cache. It never waits while the card is idle, and there is no flip for it. |
| **R3** | A half request opens a set and starts the timer T_half. If S reaches X in that time, the server flips and P reads the whole set. If not, D reads it. |
| **R4** | A big request waits for others to share the flip with, at the longest T_half. If D writes no answer at the moment, the flip comes at once. |
| **R5** | Seats: D reads a short prompt only if it has a seat to write the answer. A flip also takes requests without a seat: P reads them, they are parked in the cache and written as soon as a seat is free. |
| **R6** | A prompt D is reading moves to P if S, with the rest of this prompt, grows beyond X. Only a prompt that is being computed counts, not one that has merely been granted its turn. |
| **R6k** | A short prompt stays on D to its end. Its rest does not count towards S. |
| **R7** | No flip below X. If D cannot take a request below X, that is a defect and no reason for a flip. |
| **R8** | If D writes no answer, nothing is waited for: D reads the set if S is below X, otherwise P does. |
| **R9** | A request only P can read counts as big. A request with pictures is classed by its u like any other if D can load the picture encoder. |
| **R10** | T_half is a setting and is not computed. The server measures its flips and reports when T_half is more than 30 % off half of what a flip there and back takes. |
| **R11** | The front decides alone. Ranks get finished sets and decide nothing by themselves, so they cannot disagree. |

## Examples

With X = 6 000, half X = 3 000 and T_half = 1.5 seconds, while D is writing an answer:

* 2 000 tokens arrive: short. D reads them at once.
* 4 000 tokens arrive and, one second later, 2 500 more: the first is half and opens a set, the second is short and is read at once. After 1.5 seconds S is 4 000, so D reads the set.
* 4 000 tokens arrive and, one second later, another 4 000: S is 8 000, so the server flips and P reads both.
* 20 000 tokens arrive: big. The flip comes with the next half or big request, at the latest after 1.5 seconds.

On a start without groups P and D (Form B) nothing flips. R2 and R2z hold there as well.
