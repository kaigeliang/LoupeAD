# Frozen CoinDefect development baselines

This is a prepared, **unrun** image-level baseline, not a novel candidate. It was frozen before this task inspected or decoded the coin archive. It requires publisher verification, the safe inventory and a 540-image materialization with no exact byte or decoded-RGB duplicates. It compares K4 identity references and eight-angle references with one-, two- and four-view query score readouts. A fixed normal-calibration maximum sets each arm's threshold. The planned 2,208-forward GPU run uses only development data, including all 464 public test images; three reference seeds reuse those queries. It does not establish near-duplicate or physical-item independence, pixel localization, independent confirmation, deployment false-alarm rate, or exclusive-GPU timing.

A synthetic score fixture verifies tie-aware AUROC, thresholding, fixed role counts, paired decision transitions and invalid-row rejection. It does not validate model features or real dataset behavior. No coin model inference has run.

## Pre-execution revision

Version 1.0 was never executed. Review found that its preflight checked materialized file hashes but did not require a separate member-to-ZIP and frozen-role audit. The preserved [v1.1](../coindefect_baseline_v1_1/README.md) adds that gate without changing experimental arms, metrics or budgets; use v1.1 if all real-data prerequisites later pass.
