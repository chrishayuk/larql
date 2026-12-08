research(gw-element-1): spent-confirmation guard and CI hardening

- bench/gw-element-1/confirm-01.SPENT.json: a version-controlled declaration
  that confirm-01 is spent (protocol r2 sha, run RUN-20261122-023716-01262,
  result 6320, the 25 targets, the 35-element sealed split, record hashes).
- scripts/gwelem_spent.py (+ tests): fails closed if the declaration is
  missing or malformed, if the protocol to run is r2, or if any target is in
  the spent split. It needs no local output/ marker, so a fresh checkout
  refuses too.
- The guard is called in the orchestrator's prepare and execute and in the
  preflight, before anything sealed is touched.
- rustfmt on the 8 archived examples; three behaviour-preserving clippy
  fixes (is_none_or, `< layers`, a type alias); regenerated workspace facts.

The executed bytes stay in the previous commit.
