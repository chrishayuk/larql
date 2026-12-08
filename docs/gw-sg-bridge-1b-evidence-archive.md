# GW-SG-BRIDGE-1B — raw evidence archive

**Status:** archived 2026-11-14. This document records where the raw outputs
behind [the GW-SG-BRIDGE-1B result](gw-sg-bridge-1b-results.md) are kept. It
adds no gate, re-runs nothing and changes no conclusion.

## What is archived

`output/gw-sg-bridge-1/`, 10 files (about 6 MB). `output/` is gitignored, so
these bytes are not committed.

| File | What it is |
|---|---|
| `census/` (manifest, `natural.jsonl`) | natural-only census of protocol 1's 270 prompts, which closed that protocol unsealed |
| `census-1b/` (manifest, `natural.jsonl`) | natural-only census of 1B's 120 prompts, bound by the seal |
| `replay-1b/` (manifest, `outcomes.jsonl`) | the sealed replay: every arm of every row |
| `adjudication-1b.json` | output of `scripts/gwsgbridge1_report.py` |
| `census.stderr`, `census-1b.stderr`, `replay-1b.stderr` | runner progress lines |

The per-file SHA-256 manifest is kept beside the sealed protocol:
[`gwsgbridge1b-raw-outputs.sha256`](../bench/gw-sg-bridge-1/gwsgbridge1b-raw-outputs.sha256)
(sha256 `4ddf3cfe515f2b3569da5202658b07af16c863570b4e74339e3ac6527b84d8f8`,
paths relative to `output/`). The adjudication, replay manifest and 1B census
manifest are also copied there.

## Where it is

| | |
|---|---|
| Registry experiment | `gw-sg-bridge-1b` (`EXP-20261114-131301-00984`), programme `larql` |
| Registry run | `RUN-20261114-144403-01172`: `workspec.kind = local-execution-record`, not for a worker to claim |
| Archive artifact | **2445**: `gdrive://1ky4clIpEr7PIaN4l_CqXEDr3KD2DGH58`, `gw-sg-bridge-1.tar.zst` |
| Archive sha256 | `c31f699327ffa98ae6f965fbcbd37028d9f646ce088dd97a6ed91445144e1c92` (1,017,376 bytes; tar + zstd -19) |
| Manifest artifact | **2446**: `gdrive://1L8XDpf3GI_ka9kFXRXv541UChfntN10M`, `gw-sg-bridge-1.sha256` |

## Retrieval

Download `gw-sg-bridge-1.tar.zst` from the Drive file above while signed in as
its owner, then:

```bash
shasum -a 256 gw-sg-bridge-1.tar.zst
# expect c31f699327ffa98ae6f965fbcbd37028d9f646ce088dd97a6ed91445144e1c92
zstd -dc gw-sg-bridge-1.tar.zst | tar -xf -
shasum -a 256 -c <larql>/bench/gw-sg-bridge-1/gwsgbridge1b-raw-outputs.sha256
```

To re-verify the adjudication from a restored copy, place the directory at
`output/gw-sg-bridge-1/` in a checkout holding the sealed protocol, its
document and the four bound scripts unchanged, and run from the repository
root:

```bash
python3 -B scripts/gwsgbridge1_report.py \
  bench/gw-sg-bridge-1/gwsgbridge1b-protocol.json \
  output/gw-sg-bridge-1/replay-1b <new-output>.json
```

It also needs the model container at the path the sealed protocol names,
because the seal binds the container's index files.

## Verification performed

1. The manifest was built from the original `output/gw-sg-bridge-1/` (10
   files).
2. The archive was extracted into a fresh directory and all 10 files matched
   the manifest, with no extra files.
3. On upload the registry recorded the same SHA-256 for both artifacts, and
   Drive reports the same byte sizes (1,017,376 and 1,018).
4. The original `output/gw-sg-bridge-1/` still matches the manifest and has
   not been moved or deleted.

Not performed: a byte-for-byte download back through the registry. Its
download endpoint redirects Drive-backed artifacts to a Google sign-in page,
so an unattended round trip was not possible. GW-CAR-1B's archive, which is in
object storage, did get that check.
