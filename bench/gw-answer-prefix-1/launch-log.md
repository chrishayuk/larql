# GW-ANSWER-PREFIX-1 — launch log

Audit record of every launch of the held-out run. Not part of the freeze.

| # | Started (UTC, 2026-11-14) | Outcome |
|---|---|---|
| 1 | about 18:08:20 | Stopped by the operator within seconds, during model load. It was launched in the same step as the registry call, whose connection dropped, so the registry entry was unconfirmed. The runner had not created its attempt directory. No row was observed and nothing was written except an empty log. Not an attempt under the protocol, which defines an attempt as a subdirectory. |
| 2 | about 18:08:40 | `output/gw-answer-prefix-1/readout/attempt-01`. Started after the registry entry `gw-answer-prefix-1` (created 18:08:21) was read back and confirmed. |

The empty log of launch 1 was at `attempt-01.log` and was overwritten by
launch 2's log of the same name.
