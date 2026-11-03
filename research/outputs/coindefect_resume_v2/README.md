# Bounded development archive continuation after DNS failure

The earlier attempt stopped with temporary name-resolution failure after 207 verified-length range chunks. After name resolution recovered, this separately frozen v2 copies and hashes those completed chunks into a new directory and continues remaining bounded 256 KiB requests; it does not mutate the failed attempt. This is a background data-acquisition task, not the main experiment. A complete publisher size/MD5 check remains mandatory before any archive inventory. The synthetic transport fixture forces one short response and verifies safe continuation and assembled-file checksums; it does not validate the live archive.

The v2 continuation stopped after 481.38 seconds due to HTTP 504 at chunk 267. Its failure receipt and 271 completed chunks are preserved in the isolated remote directory. There is still no assembled, publisher-verified archive; the user-requested model experiment did not use it.
