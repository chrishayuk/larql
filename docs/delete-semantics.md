# `DELETE` removes the computation: proposal

**Status:** approved by the owner on 2026-12-12. Implementation follows in separate pull requests, each qualified
before it merges.

## 1. What happens today

`DELETE FROM EDGES WHERE layer = L AND feature = F` records `{"op": "delete", "layer": L, "feature": F}`. What that
does depends on the container.

| | VINDEX2 | VINDEX3 |
|---|---|---|
| `SELECT`, `WALK`, `DESCRIBE` | slot hidden | slot hidden |
| `INFER`, slot added by a compose `INSERT` | removed | removed: the stored slot runs again (#935) |
| `INFER`, slot stored in the container | removed: the walk gives it an activation of zero | **still computed** |
| `COMPILE INTO VINDEX` | gate row and down column written as zeros | refused: a hidden slot has no physical form |

So the same patch gives different answers on the two formats, and on VINDEX3 browsing and `INFER` disagree. These
statements come from reading the code (`patch/overlay.rs`, `into_vindex.rs`, `knowledge/overlay.rs`). Step 1 in
section 6 turns each into a test before anything changes.

Asserted facts (`delete_knn`, `delete_knn_fact`) are entries in a list, not slots. Deleting one already removes it
from both reads and answers, and this proposal does not touch them.

## 2. Proposed meaning

For a dense feed-forward layer, slot `F` adds `down[:, F] * activation(F)` to the residual. Deleting the slot sets
its gate row, its up row and its down column to zero. No other slot's weights change.

The zero down column alone makes the contribution zero for every input. The gate and up rows go too so that nothing
else still sees the slot: an observer records no activation from it, a gate scan cannot find it, and a compiled
container holds no trace of it. The existing `OperandEdit::Row` and `OperandEdit::Column` express all three, so
execution, `COMPILE` and the override proofs need no new mechanism. The stored container is never written, so
removing the patch restores the original exactly.

**Everything derived from the slot follows:**

| derived state | after the delete |
|---|---|
| `SELECT`, `DESCRIBE`, `WALK`, the gate index | the slot is absent |
| observations and captures | its activation is zero where the layer's gate makes it so, and its contribution is always zero |
| resident images, K/V state, cached results | belong to the old weights, so they are not used: the edit is part of the execution identity |
| `COMPILE INTO VINDEX` | the three vectors are zero in the new container |

**Fidelity.** In exact arithmetic this equals removing the slot. In floating point it is not always bit-identical to
a model built without the slot, because the sums can be grouped differently. The contract is *the model whose stored
gate row, up row and down column are zero*, which is exact and testable, and not *the model with one fewer slot*.

**After the delete:**

- `SELECT` and `DESCRIBE` list nothing for the slot. A compiled container needs the same rule: a down column that is
  entirely zero has no label. Otherwise the label would be derived from a vector of equal scores.
- `UPDATE` that sets only a label on a deleted slot is refused, because the slot computes nothing to label. Today it
  brings the slot back.
- A compose `INSERT` may reuse the slot. It writes all three vectors.
- `COMPILE INTO VINDEX` writes the three zero vectors instead of refusing.

**Refused, not approximated:** a routed (mixture of experts) layer. A slot there belongs to one expert, and the
overlay cannot address it yet. The refusal comes before anything is recorded.

## 3. Existing patches keep their meaning

The new meaning gets a new operation name. `delete` is not changed.

| operation | meaning | written by |
|---|---|---|
| `delete` | as today on each format | releases before this change |
| `remove_slot` | section 2 | `DELETE` after this change, on VINDEX3 |

This is the method `delete_knn_fact` already uses. An older release that meets `remove_slot` refuses the whole patch,
because an unknown operation is a parse error. It cannot run half of it, or read it as the old `delete`.

The alternative is a higher `version` in the patch file. No reader of a patch checks `version` today, so an older
release would accept the file and apply the old meaning. That is the silent change we are avoiding.

**Telling people.** Applying a patch that holds `delete` on VINDEX3 succeeds and prints, once per patch: *"N deleted
slots are hidden but still computed. This patch predates `remove_slot`. Run MIGRATE PATCH to remove them."*

**Migration** is explicit and writes a new file: `MIGRATE PATCH "old.vlp" INTO "new.vlp"`. It rewrites each `delete`
as `remove_slot`, keeps the order and every other operation, and reports the count. It never edits the original. The
statement is new, so no existing script changes.

## 4. VINDEX2

Nothing changes. Its `delete` already removes the computation, and decision 2 says not to extend it. VINDEX2 refuses a
`remove_slot` patch with a message that names the format. `DELETE` there keeps writing `delete`.

## 5. What it costs people

- A script that runs `DELETE` and then `INFER` on VINDEX3 gets a different answer. That is the purpose, and it is a
  behaviour change in a released statement, so it goes first in the release notes.
- A patch saved by a new release does not load in an older one.
- Deleting a slot by a label can damage the model: the label is the slot's strongest output, not all it does. The
  statement should report how many slots it removed, as it does now, and the documentation should say this plainly.

**Draft release note.** *`DELETE FROM EDGES` on a VINDEX3 model now removes what the edge computes. Before, it hid
the edge from `SELECT` and `DESCRIBE` while `INFER` went on using it. Patches you have already saved behave exactly as
before and print a notice when applied; `MIGRATE PATCH` converts them. Patches saved by this release need this
release or later. VINDEX2 models are unaffected.*

## 6. Order of work and tests

Each step is its own pull request.

1. **Pin today's behaviour**, one test per cell of the table in section 1. If a cell is wrong, this document is
   corrected first.
2. **The operation:** `remove_slot`, its validation, and its place in `Vindex3` execution. `DELETE` still writes
   `delete`.
3. **`COMPILE`, browsing a compiled container, and `MIGRATE PATCH`.**
4. **`DELETE` writes `remove_slot`**, with the notice, the LQL reference and the release note. Only this step changes
   what a user sees.

The tests that decide it:

- **Against an independent model.** A container encoded from a checkpoint whose three vectors are zero, run clean,
  gives the same logits bit for bit as the original plus `remove_slot`, on the reference backend. A control that
  removes the wrong slot must fail.
- **On stored quantised weights.** Zeroing a row or column and quantising again can change the scale shared with neighbouring
  values. The test states which stored representation ran. If neighbours move, the result is reported as measured and
  is not called exact.
- **Compiled equals live:** the same comparison after `COMPILE INTO VINDEX`.
- **Reversal:** remove the patch, and the logits are the original's bit for bit.
- **Overlapping edits and rollback:** a delete on a slot that another patch or a stored-weight edit also changes is
  refused or applied in a stated order, and a refused patch leaves the session as it was.
- **Order:** delete then insert, and insert then delete, in one patch and across two. The random-sequence test gains
  the operation.
- **Old patches:** a file holding `delete` gives the same logits as before this change.
- **Old readers:** release 0.5.0 refuses a `remove_slot` file.

## 7. Decisions

| question | answer |
|---|---|
| A new operation, with `delete` left alone? | **Yes.** Existing patches are never silently reinterpreted |
| What must an older reader do with the new operation? | Refuse the patch, not skip the operation |
| Is a notice enough when an old `delete` patch is applied? | Not answered separately. The proposal stands: a notice, because a required flag would break scripts |
| `MIGRATE PATCH` as a statement or a command? | Not answered separately. The proposal stands: a statement. It comes last, so it can still change |
