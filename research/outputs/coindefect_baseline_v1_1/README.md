# CoinDefect development baselines v1.1

This frozen and unrun revision adds a required passing [independent payload and role audit](../coindefect_materialization_audit_v1/README.md) tied to the exact materialization manifest, archive, selection and audit protocol. It verifies the audit source hash and all 540 materialized file hashes in preflight. The original v1.0 was frozen but never executed; its insufficiently explicit independent provenance gate was identified before any real archive inventory or inference. Baseline arms, score formula, threshold, metrics and 2,208-forward limit are unchanged. The synthetic end-to-end fixture passes with a valid audit and rejects a tampered audit receipt, without model inference. The score analysis fixture also passes.

No authentic data has yet passed these gates. All intended public test images are development, and no pixel-localization or independent-confirmation claim follows.

A CPU-only integration fixture on kliang-server generated 540 synthetic 4×4 images, a fake encoder and fake reference rotations; the baseline pipeline produced 2,208 simulated forwards, 6,336 score rows, 15 fake-distance parity records and complete analysis. `CUDA_VISIBLE_DEVICES` was empty. This verifies pipeline wiring and cardinalities, not real DINO behavior, transforms, CUDA, numerical accuracy or experimental performance. The [receipt](cpu_fixture/receipt.json) contains the remote log path and SHA-256.

## Pre-execution revision

Version 1.1 was not executed on real CoinDefect data. The separately frozen [v1.2](../coindefect_baseline_v1_2/README.md) adds a cross-role near-duplicate screening gate before model execution. Exact hash agreement alone does not rule out visually similar captures or acquisition-group overlap.
