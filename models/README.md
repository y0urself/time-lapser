# Hand models

Run one command from the project root. With an installed CLI you can omit
`uv run --locked --extra <backend>`.

```sh
uv run --locked --extra yolo castlestube-cleanup download-model yolo
uv run --locked --extra mediapipe castlestube-cleanup download-model mediapipe
```

Already have the file? Copy it here with the name below. The same command
checks the existing file offline. If the hash differs, the command leaves the
file untouched. Move it aside before retrying or use `--hand-model` for a
different model you trust.

| Original download | Bytes | SHA-256 |
| --- | ---: | --- |
| [YOLOv10x_hands.pt](https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/models/YOLOv10x_hands.pt) | 64,252,091 | `f7925d7b03883de8c2efa763e7c6c8278f870a8f4c321e881882efa52ef3ea6e` |
| [hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) | 7,819,105 | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |

The [model catalog](../castlestube_cleanup/models.py) pins each original file.
Downloads are explicit. Video processing checks the selected default in
`models/` before loading it. Custom paths and legacy files are user-managed.

Weights stay out of Git and package builds. See [HaGRID](https://github.com/hukenovs/hagrid),
[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
and the [distribution notes](../docs/distribution.md#model-redistribution-and-licenses)
for sources and licensing.
