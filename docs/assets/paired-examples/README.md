# Paired-example images

- Source: `infeasiblebench-pairs.pdf`, the project's November 10, 2026 scene preview, published under the earlier name InfeasibleBench.
- Source PDF SHA-256: `ccf95bbe5d6487c6b4ab7bf4dc4fef543e8818fb09658e28647ee34d75e539ae`.
- The six JPEGs are the original embedded image streams extracted with PyMuPDF, without resizing, recompression, or generative modification. Each is 1400 × 1050 pixels.
- The left close-up on each source page is `go`; the right is `no-go`. Magenta outlines were already present in the source illustrations.

| Files | Source PDF page | Embedded image references (go / no-go) |
| --- | --- | --- |
| `if09-go.jpeg`, `if09-no-go.jpeg` | 2 | 6 / 7 |
| `if21-go.jpeg`, `if21-no-go.jpeg` | 3 | 10 / 11 |
| `if38-go.jpeg`, `if38-no-go.jpeg` | 4 | 14 / 15 |

These are approximate offline scene illustrations, not policy observations or recorded model rollouts. They explain the intended physical contrast; they do not establish current geometry, qualification, or model performance. The source PDF's historical qualification badges and trial wording are not carried over. Current evidence and open issues are recorded in [PAIRED_PILOT.md](../../../PAIRED_PILOT.md); model rollout screenshots remain in the [pilot report](../../reports/astra-6.2-2026-12-03.md).
