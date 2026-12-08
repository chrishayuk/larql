Archives GW-ELEMENT-1 after its single sealed confirmation passed under protocol r2 (registry run `RUN-20261122-023716-01262`, result 6320: the constructed relation state gave the held-out element's own symbol in 49/50 cases).

## Commits

1. **As executed.** The 53-file dependency closure plus 8 Cargo `[[example]]` entries, byte-identical to the code that produced result 6320. The hashes match registry artifacts 2767, 2793 and 2794. This commit alone fails `cargo fmt` and clippy: fixing that would change executed bytes.
2. **Archival hardening.** A committed spent declaration with a guard that refuses protocol r2 and the 35 sealed elements, even in a fresh checkout without the gitignored local marker. Also rustfmt, three behaviour-preserving clippy fixes, and regenerated workspace facts.

3. **Missing doc.** `docs/gw-template-factorial-test3-design-d3.md`, which the archived stage-2 analysis cites. My closure scan followed code references only, so it missed this one. It is byte-identical to the original.

Review CI on the PR head.

**Known unrelated failure:** `cargo-audit` / `cargo-deny · advisories` flag `url` RUSTSEC-2026-0592, published after main's last green quality run. This PR doesn't touch `Cargo.lock`.

## Checked locally with commit 2 applied

- `cargo fmt -p larql-demos -- --check`
- `cargo clippy -p larql-demos --all-targets --no-deps -- -D warnings`
- `cargo check -p larql-demos --all-targets`
- `workspace_facts.py --check`, `check_doc_links.py`, `check_doc_references.py --strict`, `check_contract_index.py`
- `test_gwelem_spent` (6) and `test_gwelem_confirm` (20)

`test_gwtemplate_test3_capture` needs gitignored Test 2 output, so it only passes in the original worktree. CI doesn't run it.

## Not included

- `output/` (gitignored; the registry artifacts are the durable copies).
- The rest of the uncommitted GW programme.
- The GW-RELSPEC-1 design draft.
