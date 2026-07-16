# Reproduced Tracking Results

All rows below use the same test split and the official TrackEval conversion. The 303 duplicate test annotations with repeated `(frame, track_id)` keys are removed consistently for every method.

| Method | HOTA | MOTA | IDF1 | IDSW | Frag |
|---|---:|---:|---:|---:|---:|
| Official OC-SORT, same detector | 35.27 | 9.23 | 40.34 | 6277 | 7193 |
| Official BoT-SORT, same detector, no ReID | 38.68 | 4.31 | 45.01 | 7829 | 6847 |
| Official BoT-SORT, same detector + query features | 40.01 | 6.40 | 47.51 | 4337 | 6792 |
| Stage 2 | 42.41 | 20.59 | 52.48 | 2900 | 7194 |
| ReID+Motion | 42.49 | 25.92 | 53.19 | 1646 | 6825 |
| Temporal EMA K=5, beta=0.50 | 42.47 | 26.05 | 53.22 | 1468 | 6871 |
| Temporal GRU K=5, beta=0.50 | 42.58 | 26.08 | 53.60 | 1448 | 6879 |

Sequence-level paired bootstrap with 10,000 resamples shows that Temporal GRU reduces ID switches by 198 relative to ReID+Motion (95% CI: 9 to 397 fewer). The corresponding paired intervals for HOTA, MOTA, and IDF1 include zero, so those point-estimate changes should not be described as statistically established improvements.
