# FFN output cache

`WalkFfn` can keep the outputs it has computed and return one again when a similar input comes back. It is **off by
default**, and only the demo and the benchmark turn it on. See [ADR-0002](adr/0002-ffn-activation-cache.md) for the
original design.

## It is approximate

The cache key is a 64-bit hash of the residual with each value rounded to 1/256. Two residuals that round to the same
values share an entry, so a hit can return the output computed for a slightly different input. Nothing bounds that
error, so do not use the cache where results must match an uncached run.

## Use

```rust
use larql_inference::vindex::WalkFfn;

let walk = WalkFfn::new(weights, &index, top_k).with_l1_cache(num_layers);

// ... run layers ...

if let Some((hits, misses)) = walk.l1_cache_stats() {
    println!("{hits} hits, {misses} misses");
}
```

Entries last as long as the `WalkFfn`. The cache is skipped when:

- the call has more than one position, as prefill does;
- the layer has overrides, because an edit can change the output without changing the input;
- the call is observed or traced, since a stored output has no activations to report.

Each layer holds up to 4,096 entries. Once a layer is full, new outputs are not stored and nothing is evicted.

## Benchmark

```bash
cargo run --release -p larql-inference --example bench_ffn_cache -- \
  --model google/gemma-3-4b-it \
  --vindex path/to/gemma3-4b.vindex \
  --top-k 8092 \
  --iters 200
```

## The server has no FFN cache

`larql-server` used to carry one shared by all clients. Its key was the set of features that fired, without how
strongly they fired, although the output depends on both: two different inputs could share an entry. It needed gate
vectors on the heap, and a loaded vindex maps them, so it never filled. It was removed in December 2026. A replacement
would have to key on the exact input, the model and its edits.
