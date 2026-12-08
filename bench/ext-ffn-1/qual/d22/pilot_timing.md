# D22 pilot timing and fallback decision (recorded before any screen result exists)

Pilot (dummy prompt, layer 4, MPS, machine shared and on battery, 2026-11-21):
- batched against single logits: max abs difference 5.7e-5, same argmax on all five prompts;
- S: 3 steps in 9.3 s; M (five prompts batched): 3 steps in 8.9 s; evaluation batch of 16 prompts: 12.7 s.

Projection for 6 facts: 180 optimisations at 1–3 s per step and 50–300 steps, plus ~15 s of evaluation
each, is well over three hours (M alone could be 5 hours or more if it uses most of its budget).

**Decision under the declared fallback: the screen uses the first four screen facts in draw order**
(Wendium, Glimack, Duskux, Rilline): 120 optimisations. Validation still uses all six validation facts.
