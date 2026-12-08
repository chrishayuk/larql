research(gw-element-1): archive the sealed confirmation code as executed

GW-ELEMENT-1 confirm-01 ran once under protocol r2
(sha256:74f1fb791c6cd24130b5991bacdb20e665102d6053bfc8dac9de20de69c85a10)
on 2026-11-22 and passed: registry run RUN-20261122-023716-01262,
result 6320 (C2 own-symbol top-1 0.98, 49/50).

This commit is the full dependency closure byte-identical to the files that
executed: the GW-ELEMENT-1 scripts, the Test 3 and GW-COMPRESS modules and
Rust examples they import or run, their tests, the protocol docs, and the
Cargo [[example]] entries. Hashes match the registered artifacts
(orchestrator d437f5e1, preflight 97991827, runner source ce6163d8).

It is deliberately not rustfmt- or clippy-clean: changing a byte would break
the link to the evidence. The next commit carries the maintenance changes.
