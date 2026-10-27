# Bounded segmented continuation

A new manually initiated attempt follows the stopped transfer and a successful 21,904-byte missing-tail probe. It copies hash-checked prior chunks into a fresh output, reads remaining ranges in 256 KiB segments and permits at most four positive-progress short-response continuations per 1 MiB chunk. HTTP errors, timeouts, zero progress, range mismatch and failed final checksum stop the attempt. The frozen cap is two hours and four concurrent workers. No archive contents will be listed, decoded, extracted or evaluated during acquisition; only the full publisher size/MD5 can certify the assembled release.

A synthetic localhost transport test forced a positive-progress short response and verified that the next request started at the missing byte, the assembled artificial 11 MiB file matched both MD5 and SHA-256, and the stopped test directory was removed. This verifies that branch of the transfer implementation; it does not verify the live server, real data or every failure path. Reproduction: `python3 scripts/p1/test_coindefect_resume_transport.py`.

## Attempt 01 stopped

The frozen continuation stopped after 1,414.12 seconds with `URLError: Temporary failure in name resolution` while requesting chunk 205. Its failure receipt records 207 completed chunks and preserves all partials and the earlier attempts. No complete archive or publisher-checksum receipt exists; it was not inventoried or used. The active research mainline does not wait for this download.
