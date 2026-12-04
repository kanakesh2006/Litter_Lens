| Model | imgsz | mAP50 | mAP50-95 | Precision | Recall | CPU ms/img (forward) | CPU ms/img (end-to-end) | Size (MB) |
|---|---|---|---|---|---|---|---|---|
| yolov8n | 640 | 0.191 | 0.138 | 0.233 | 0.273 | 40.6 | 44.0 | 6.5 |
| yolo26n | 640 | 0.178 | 0.125 | 0.282 | 0.266 | 41.6 | 44.4 | 5.4 |

Test split: 225 images. Sorted by mAP50-95. CPU timing: batch 1, median over 50 test images after warm-up (end-to-end = preprocess + forward + NMS). On a laptop CPU, timings vary by about 10 ms between runs, so smaller gaps are noise.
