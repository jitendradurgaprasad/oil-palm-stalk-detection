# YOLOv8m held-out test comparison

Both rows use the copied 13-image test split (154 labeled stalk boxes). The Baseline V2 row comes from the saved evaluation for this same updated test set. YOLOv8m was selected by validation and then evaluated once on the test split.

| Metric | Baseline V2 | YOLOv8m |
| --- | ---: | ---: |
| Precision | 0.634 | 0.646 |
| Recall | 0.630 | 0.429 |
| F1 | 0.632 | 0.515 |
| mAP@50 | 0.604 | 0.533 |
| mAP@50–95 | 0.258 | 0.256 |
| False positives | 45 | 45 |
| False negatives | 53 | 81 |
| CPU inference time/image | 214 ms | 613 ms |

On this test set, YOLOv8m had slightly higher precision but substantially lower recall and F1, with 28 more missed stalks and nearly three times the CPU inference time. It did not improve overall stalk detection/counting versus Baseline V2, so keep Baseline V2 as the default. YOLOv8m remains available in the local model selector for direct image comparisons.

Test metrics are specific to these 13 images; a larger independent test set would give a more reliable estimate.
