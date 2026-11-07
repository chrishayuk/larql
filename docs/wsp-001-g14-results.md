# WSP-001 G1.4 result: LARQL parity on the edited p50c model

Written after the run. The frozen protocol is `docs/wsp-001-g14.md`; its bytes are unchanged and still hash to
the value pinned in `bench/wsp-001/g14/FREEZE.json`. The run finished at about 19:43 UTC on 2026-11-07, and the
compare at about 19:48 UTC.

Packaging note: this section was first appended to the frozen record after the run. It was then moved here,
so the frozen record keeps its pinned bytes. Its text is unchanged apart from this header.


**G1.4: PASS.** Both sets passed, with 0 misses (`bench/wsp-001/g14/g14_results.json`; run record
`larql_run.json`).
- **Run:** LARQL ran the pinned binary on the pinned container, taking 101 min for 24 sequences and 8 greedy
  streams.
- **Freeze:** the runner checked FREEZE (`f72b53e0…`) at start, and every frozen file was re-hashed unchanged
  before the compare.

| set A / set B | G1.4 (edited) | G0.4 (base), for scale | T |
|---|---|---|---|
| L15 rel_rms max | 8.7e-6 / 5.8e-6 | 8.7e-6 / 5.0e-6 | 4.3e-5 |
| L19 rel_rms max | 6.3e-6 / 6.3e-6 | 6.4e-6 / 6.3e-6 | 5.1e-5 |
| L23 rel_rms max | 7.1e-6 / 8.3e-6 | 7.6e-6 / 8.3e-6 | 4.5e-5 |
| final norm (last position) rel_rms max | 6.2e-6 / 7.8e-6 | 5.8e-6 / 7.3e-6 | 6.3e-5 |
| largest fraction of any plane tolerance used | 0.397 / 0.381 | 0.397 / 0.381 | 1 |
| logits, TF all positions: rel_rms max | 7.1e-6 / 7.3e-6 | 7.1e-6 / 7.5e-6 | |
| logits, TF all positions: KL max | 7.4e-10 / 2.1e-10 | 1.0e-9 / 3.1e-10 | |
| top-1 agreement (P last / TF all) | 12/12, 2,496/2,496 / 12/12, 3,211/3,211 | | |
| greedy, 128 tokens | 8 of 8 identical, no divergence | | |

**Reading.**
- LARQL's distance from HF on the edited model is the same size as on the base model, at every plane, the
  edited layers 15 and 19 included.
- The edit moves these planes by a median of about 0.2 rel_rms (G0.5), roughly 10⁴ times this gap. So LARQL
  executes the patched weights as HF executes the published checkpoint, within the C-1 floor, on these
  inputs.

**What this does not establish (unchanged):**
- the final norm is gated at the last position only;
- TF crosses modes (LARQL decode against HF prefill);
- greedy agreement covers 128 tokens; G0.6's 256 tokens was not run;
- G0.2 and G0.3 stay separate;
- verification used the declared D17 workaround, and #731 stays open;
- D18 (#732) is untouched;
- nothing here is behavioural (G4), structural (G2) or about an independent verifier (G3).
