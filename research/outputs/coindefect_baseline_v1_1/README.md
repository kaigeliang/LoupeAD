# CoinDefect development baselines v1.1

This frozen and unrun revision adds a required passing [independent payload and role audit](../coindefect_materialization_audit_v1/README.md) tied to the exact materialization manifest, archive, selection and audit protocol. It verifies the audit source hash and all 540 materialized file hashes in preflight. The original v1.0 was frozen but never executed; its insufficiently explicit independent provenance gate was identified before any real archive inventory or inference. Baseline arms, score formula, threshold, metrics and 2,208-forward limit are unchanged. The synthetic end-to-end fixture passes with a valid audit and rejects a tampered audit receipt, without model inference. The score analysis fixture also passes.

No authentic data has yet passed these gates. All intended public test images are development, and no pixel-localization or independent-confirmation claim follows.
