# CoinDefect6k ranged development acquisition

This separate, manually initiated acquisition follows a failed full transfer and a bounded successful 1 MiB range probe; it does not silently retry the failed attempt. The frozen protocol defines four workers, 1 MiB ranges, a two-hour wall limit, no automatic retry, exact response and length checks for every range, and whole-archive publisher MD5/size verification. Contents may only be used after verification and a separate frozen safe inspection plan. This is development data, not independent confirmation.

## Attempt 01 stopped

The attempt ended after 153.18 seconds with `TRUNCATED:2:1026672`; 9 of 565 chunks were complete and two partial files were preserved. No complete archive or integrity receipt exists. The failure and complete chunk metadata are saved in `attempt01/failure.json`; the original remote directory remains intact. The process did not automatically retry. A separately frozen, single missing-tail range probe is intended to test recoverability, without asserting that either the partial chunk or archive is authenticated.
