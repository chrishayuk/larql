# GW-ELEMENT-1 archive: where the executed bytes are

**Class:** RECORD (2026-12-13)

This archive holds the code that produced GW-ELEMENT-1 result 6320. The bytes that actually ran are commit
`56f862457` ("archive the sealed confirmation code as executed"). They match registry artifacts 2767, 2793 and
2794. That commit is the authority for "what ran". It stays reachable on `main` because the PR is merged with a
merge commit, not squashed.

The files at the tip of this archive are derived from those bytes in two ways:
- `rustfmt`;
- three behaviour-preserving clippy fixes (`25dfd7fc1`).

To compare a derived file with the executed one, run
`git diff 56f862457 -- <path>`. To recover the executed bytes, run `git show 56f862457:<path>`. Any later change
to these files must also be a separate, labelled commit and must not be presented as the executed artifact.

## File-length exception (owner decision 2026-12-13)

Three examples exceed the repository's 800-line ceiling:

| File | Lines |
|---|---|
| `crates/larql-demos/examples/inference/gwelem_band_runner.rs` | 1085 |
| `crates/larql-demos/examples/inference/gwtemplate_xpos_runner.rs` | 851 |
| `crates/larql-demos/examples/inference/gwcompress_band_runner.rs` | 815 |

They are exempt because splitting them would change the executed artifact. The exception covers these three
immutable research records only. It is not a precedent for live code, and the general rule is unchanged.
