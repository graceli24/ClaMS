# Correlation evaluation fixture

- 20 source points (IDs 0–19), each with four neighbors.
- Four clusters (IDs 0–3), each with five points.
- Each graph record has an ID line and a distance line. The leading distance is the dummy source distance.
- Neighbor order is intentional; distances are placeholders for the parser.

Expected aggregate results when comparing the first k neighbors:

| k | Same cluster | Different cluster | Correlation |
|---:|---:|---:|---:|
| 1 | 12 | 8 | 60.0000% |
| 2 | 24 | 16 | 60.0000% |
| 3 | 32 | 28 | 53.3333% |
| 4 | 40 | 40 | 50.0000% |

