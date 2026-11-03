# Independent development payload and role audit

This CPU audit is frozen before real archive access. After the archive passes publisher MD5/size and the 540-image materialization finishes, it independently rereads every selected ZIP payload, verifies the archive and provenance chain, recomputes the selected roster with the shared selector, checks role and defect metadata, compares ZIP bytes to materialized file SHA-256, recomputes decoded RGB hashes and rejects exact duplicates. The audit uses the same selection implementation as materialization, so selection logic is not independently reimplemented. It does not establish near-duplicate, acquisition-group, physical-item or confirmation independence.

A generated fixture checked successful audit, duplicate rejection, changed-role rejection and the baseline preflight's audit gate. No real CoinDefect image was opened in this test.
