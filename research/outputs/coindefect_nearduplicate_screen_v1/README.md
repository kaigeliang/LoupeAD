# Conservative cross-role near-duplicate screen

Frozen before the real archive was read. After full archive verification, selection, materialization and independent 540-payload audit, this screen compares cross-role image pairs using a fixed 64-bit horizontal difference hash and a strict aligned grayscale thumbnail difference threshold. It also counts same-camera filename timestamps within one second. Any image-similarity flag holds the baseline for individual review and a separately frozen resolution; timestamp proximity alone is descriptive. No flags do not establish absence of near-duplicates, different physical objects or independent confirmation. Similar real objects may flag, and changes in pose or illumination can hide duplicates.

Synthetic helper tests check deterministic fingerprints, role grouping and timestamp parsing; they do not establish sensitivity or specificity on the real dataset. No real image has been screened yet.
