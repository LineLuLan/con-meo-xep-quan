# Sparrow in HPFN

Upstream https://github.com/JeroenGar/sparrow

Revision `6186a79ecc33ba74a4b559b74eb68910c830e073` (MIT, unchanged `LICENSE`).

All search changes are opt-in and default to upstream behaviour.

- `Cargo.toml` keeps the library and inlines upstream package and dependency
  values. HPFN owns the workspace and profiles. The CLI and unused
  `test-case` dev dependency are omitted.
- `src/config.rs` adds `SplitMode`, `split_mode` (Random) and
  `stall_handoff` (None).
- `src/optimizer/compress.rs` adds golden split positions from one random
  offset per phase and tests the sequence, bounds and upstream random draws.
- `src/optimizer/explore.rs` stalls only after feasibility, saves same-width seed repairs and resets the clock on equal or narrower feasible widths.
- Exploration stall timing and budget transfer share the start instant taken before the exploration timeout is set.
- Only a kill before a known deadline skips compression. An expired or absent deadline preserves the phase transition.
- `src/optimizer/mod.rs` transfers unused exploration time to both the
  compression timeout and shrink schedule, respects early termination
  and tests the budget calculation.
- `VENDORED.md` records provenance and local changes.

In the HPFN root, `Cargo.toml` and `Cargo.lock` select this local package.
`src/engine.rs` parses and tests `HPFN_CMPR_SPLIT`, `HPFN_EXPL_HANDOFF`,
`HPFN_SIMPL_TOL`, `HPFN_SAMPLES` and `HPFN_STRIKES`. Targeted race jobs
bypass these overrides.

2026-12-22 additions:
- `Cargo.toml` adds the feature `simd8`, which implies `simd`.
- `src/quantify/simd/overlap_proxy_simd.rs` uses 8 SIMD lanes when `simd8` is on and 4 otherwise. Tests compare both widths with the scalar overlap proxy.
- In the HPFN root, `src/engine.rs` also parses `HPFN_CONCAVITY`, `HPFN_MIN_SEP`, `HPFN_POLES` and `HPFN_FF_RATIO`, and `HPFN_SIMPL_TOL` accepts `off`. The shape and pole overrides also reach targeted race jobs.

2026-12-24 addition:
- `SeparatorConfig.symmetric` defaults to false. HPFN's `strip --symmetric`
  builds half the demand and pairs poses by a half-turn during sampling,
  GLS weight updates, exploration swaps and strip resizing.
- `LBFBuilder::construct_symmetric` retries up to 64 starts with new samples when
  two pieces that touch within f32 rounding collide after the half-turn.
  Each retry checks the optimizer's terminator before drawing a new seed.

2026-12-25 addition:
- `optimizer::wrap::optimize` searches a periodic strip with optional half-turn
  symmetry for HPFN's research command `wrap`. It uses `search_in` to sample
  one period and `WrapEvaluator` to score all interacting images, including
  a representative's own copies. HPFN certifies the exported block in f64.
  With `--slack MM`, poses remain unwrapped inside a centred box of length
  period + MM. The evaluator and tracker charge one rectangular wall loss
  and keep testing translated copies at the current period.
- `optimizer::ends::optimize` shares the exploration and compression loops
  in `optimizer::wrap` with HPFN's research command `weave`. It samples
  free pieces up to one diameter past the cut. Frozen images move together
  with the cut and contribute only to collisions with free pieces.
- HPFN: opt-in exploration shakes; default keeps upstream behaviour.
  `HPFN_SHAKE` selects `swap` (default), `turn`, `jump`, `flip` or a uniform
  `mix` in walled and periodic exploration. A turn rotates one large piece
  about its box centre. A jump relocates it and carries enclosed pieces
  back to its old pose. A flip turns a neighbourhood about the seed's box
  centre. Each orbit moves once. Targeted race jobs ignore this override.
- HPFN: `Separator::try_new` supports fixed-width separation with
  `SeparatorConfig::pinned_from`. Imported item indices at or above the
  threshold stay fixed. The tracker and its assertions ignore fixed/fixed
  and fixed/exterior contacts, preserving movable/fixed losses and GLS
  weights. Check the returned tracker's total loss for feasibility.
  Pinned strikes poll cancellation each iteration. Symmetric separation
  rejects pins. The default `None` retains ordinary search order.
