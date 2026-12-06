# Experimental prompt patch routing

`STRATA_NEMO_PREFILL_PATCH=P` changes the Nemotron prompt path when `P > 1`. Within each multi-row prompt chunk,
the router selects the ordinary top-k experts for rows `0, P, 2P, ...`. Every other row uses its patch's first row's
expert IDs, but computes its own sigmoid scores and mixture weights from its own router logits. Selection uses the
checkpoint's correction bias; mixture weights use the uncorrected sigmoid scores and the checkpoint's normalization
and scale. The final patch can contain fewer than `P` rows.

Patch boundaries restart for every chunk passed through the model, including a new `forward` call. Consequently, the
same token sequence can have different routing when it is split at different positions. A single-row forward and an
MTP verification window keep their existing decode router. This is an approximate inference mode: it changes prompt
states, so later decode outputs can change even though decode routing itself is unchanged. It is off by default.

The prompt's expert scheduler groups all rows of a chunk by expert. Patch routing changes that grouping, rather than
requiring one copy per token or per patch. With chunks of at least 512 rows, the original scheduler may queue all
non-resident experts for the next layer before that layer's routes are known. To measure this trade-off independently,
`STRATA_NEMO_PREFILL_NO_BLIND=1` disables that prompt-only blind prefetch; the decode prefetch setting is independent.

`STRATA_NEMO_PREFILL_STATS=1` logs the number and total bytes of prompt expert copies submitted to CUDA and how many
of those already-submitted experts were not needed by that layer. Submitted bytes are not a measurement of completed
PCIe traffic. The counters are printed and reset at a request's profile-report boundary; observing them can affect
timing, so compare uninstrumented runs as well.

The experimental router does not change the MTP draft block. Its fixed prompt routing is not a guarantee of unchanged
quality. Compare prompt-scoring perplexity and generated responses on matched inputs before using it for serving.
