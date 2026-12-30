# Usage reference

Use `uv run --locked castlestube-cleanup --help` for the complete parser help.
When using hands, add `--extra yolo` or `--extra mediapipe` before the command.
After installing the package with pip, run `castlestube-cleanup` directly, or
`python -m castlestube_cleanup` with that same interpreter.

## Modes

| Mode | Selection |
| --- | --- |
| `dedupe` (default) | Compare the entire source; no hand model required. |
| `hands` | Keep hand phases and configured context, plus optional camera movement. |
| `hands-dedupe` | Select activity, then remove similar frames with forward or center dedupe. |

See [design decisions](features-and-decisions.md) for processing order and limits.

## Hand models

| Backend | Extra | Model | Default confidence |
| --- | --- | --- | --- |
| `mediapipe` (default) | `mediapipe` | `hand_landmarker.task` | 0.5 |
| `yolo` | `yolo` | `YOLOv10x_hands.pt` | 0.1 |

Run `castlestube-cleanup download-model yolo` or
`castlestube-cleanup download-model mediapipe` once. The command only needs the
base package. It downloads the selected file into `models/` and checks SHA-256
before making it available. Running it again checks the file offline. On a
mismatch the command stops and preserves any existing file.

Model selection for `hands` and `hands-dedupe` follows this order.

1. An explicit `--hand-model` path, including custom models you trust.
2. The selected default under `models/`, verified against the pinned SHA-256.
   A mismatch stops processing.
3. The original filename in the base directory if the managed file is absent.

The base directory is the current working directory for the installed CLI and
the launcher's directory for `ffmpeg.py`. Processing never downloads weights.
See [sources and checksums](../models/README.md), [Windows commands](windows.md#3-download-the-hand-model-once)
and [distribution notes](distribution.md). The smaller
[HaGRID YOLOv10n hands](https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/models/YOLOv10n_hands.pt)
is available separately with `--hand-model`.

YOLO requires a hand-specific detection model, not a general COCO `person` model.
All classes in the hand/gesture model count as hands. Each worker loads its own
selected backend; the other backend does not need to be installed.

## Selection options

| Option | Default | Effect |
| --- | --- | --- |
| `--threshold` | `8` | Similarity threshold, 0–255. Higher removes more; zero removes none by similarity. |
| `--max-frames` | `5` | Forward dedupe: retained frames per similar run. |
| `--compare` | `kept` | Forward reference: `kept` or `previous`. |
| `--dedupe-order` | `forward` | `center` is available only in `hands-dedupe`. |
| `--segment-frames` | `20` | Center target for long raw hand phases; at least 2, not a hard cap. |
| `--no-equalize` | disabled | Disable histogram equalization; retune threshold. |
| `--roi X Y W H` | whole image | Normalized hand/dedupe region inside decoded image. Export and camera use full frame. |
| `--pre-frames` / `--post-frames` | `2` / `2` | Protected source-frame context. |
| `--pre-roll` / `--post-roll` | `0` / `0` | Additional context in source seconds, rounded up to frames. |
| `--bridge-gap` | `0` | Fill gaps up to this many seconds after padding. |

`--max-frames` and `--compare` do not affect center dedupe. Different raw hand
phases stay separate for center comparisons even when context joins their output.

## Speedup

Speedup is optional and runs after any cleanup mode. Choose one target per run.

| Option | Effect |
| --- | --- |
| `--speedup FACTOR` | Divide the cleaned duration by a finite factor of at least 1. For example, 90 seconds of cleaned footage at 2× gives a 45-second target. |
| `--target-duration SECONDS` | Aim for this many seconds per file. Use a positive, finite value. Shorter clips stay short. |
| `--speedup-mode` | Requires a target. Choose `smart` (default) or `uniform` for evenly spaced sampling. |

With hand detection, smart mode compares clear views before and after the
hand moves away. When a local change persists for two clear frames, it keeps
a likely placement frame and the first clear view of the result. Leave the
default two frames of hand context on both sides for this comparison.
These are visual cues and can miss small placements. Other hand context
is protected during deduplication but can be shortened during speedup.
Without a hand detector, smart mode still favors persistent local changes.
It smooths the weights across neighboring frames for more even pacing.

Both modes keep frames in order at the original frame rate. The first and last
cleaned frames and any camera movement and context protected by
`--keep-camera-motion` always stay, so the result can exceed the target.
Export adds one decoding pass and reuses the hand detections from that run.

In PowerShell, check the planned duration in the analysis report, then export
with the same settings.

```powershell
$clip = "D:\Lego Castle\clips\x.mov"
$options = @(
  "--mode", "hands-dedupe", "--hand-detector", "yolo",
  "--dedupe-order", "center", "--keep-camera-motion",
  "--speedup", "2", "--codec", "h264", "--report"
)
uv run --locked --extra yolo castlestube-cleanup $clip @options --analyze-only
uv run --locked --extra yolo castlestube-cleanup $clip @options
```

The export is `output\x_clean_smart_2x.mov`. Replacing `"--speedup", "2"` with
`"--target-duration", "180"` produces `x_clean_smart_180s.mov`. Both leave
`x_clean.mov` untouched. Add `--overwrite` to replace an existing variant.

## Detection options

| Option | Default | Effect |
| --- | --- | --- |
| `--hand-detector` | `mediapipe` | Select `mediapipe` or `yolo`. |
| `--hand-model` | backend filename | Local model path. |
| `--hand-confidence` | backend-specific | Lower accepts more candidates; higher rejects more. |
| `--hand-min-area` | `0.005` | YOLO box area / analyzed image area; 0 disables. MediaPipe ignores this. |
| `--hand-step` | `1` | Run inference every N source frames; larger values approximate phase boundaries. |
| `--hand-width` | `640` | MediaPipe maximum side / YOLO inference size (stride-rounded). |
| `--hand-device` | `cpu` | YOLO only: `cpu`, `0` for CUDA, or `mps`; requires compatible runtime. |
| `--keep-camera-motion` | disabled | Select and protect detected camera movement in any mode. |
| `--camera-threshold` | `0.002` | Global displacement / image diagonal per frame; lower keeps slower motion and more shake. |
| `--camera-width` | `480` | Maximum analysis side, at least 96. |

## Export and operation

| Option | Default | Effect |
| --- | --- | --- |
| `input` | required | Video or recursively searched folder. |
| `--ext` | `.mp4 .mov` | Accepted input extensions, case-insensitive. |
| `--codec` | `prores` | `prores`, `h264`, `h264_nvenc`; all outputs use MOV. |
| `--prores-profile` | `3` | 0 Proxy, 1 LT, 2 422, 3 HQ. |
| `--crf` | `18` | H.264 CRF / NVENC CQ, 0–51; unused for ProRes. |
| `--rotate-portrait` | `ccw` | Rotate decoded portrait frames 90° counterclockwise (`ccw`) or clockwise (`cw`) on export. Use `off` to keep portrait orientation. |
| `--threads` | min(8, CPU count) | Codec threads per video. |
| `--workers` | `1` | Concurrent videos; separate models and encoders. |
| `--overview` | disabled | Live batch progress with input-size estimates and per-worker stages. |
| `--limit-seconds` | none | Process the beginning with a distinct preview filename. |
| `--analyze-only` | disabled | Count/plan selection without encoding. |
| `--report` | disabled | Write or replace a JSON summary. |
| `--overwrite` | disabled | Replace an existing video only after successful processing. |
| `--ffmpeg` / `--ffprobe` | command names | Override executable paths. |
| `--version` | — | Print project version and exit. |

Folder scans skip `output`, temporary project folders and directory symlinks.
Exports go into `output` below the input root. Duplicate stems receive a stable
path hash. Reports sit beside exports; analysis-only reports end in
`_analysis.json`. Reports can be replaced independently of `--overwrite`.

If selection is empty, no MOV is created. If every frame survives and no portrait
rotation is needed, status is `unchanged` and no duplicate MOV is created. Existing
files remain untouched in both cases. Read reports/status when comparing runs.

## Batch overview

Add `--overview` to a video command. The live panel stays below the normal
messages. It shows elapsed time and one row per active video with its current
stage and frame count. Wide terminals also show the pass number. Redirected
output adds a plain `[BATCH]` summary after each file, without cursor controls.

- **Files** counts queue entries with a final result. OK includes written,
  analyzed, unchanged and empty selections. Skips and errors have separate
  counters. A completed queue can still contain errors and return exit code 1.
- **Input ~** weights each entry by its original size. For example, finishing
  a 1 GB clip in a batch with a second 9 GB clip completes half the files and
  10% of the size. Skipped and failed entries count as finished in both bars.
- For running files, each planned pass gets equal weight. A clip halfway through
  the first of three passes contributes one sixth of its size. Optional passes
  can end early, so the estimate may jump. With `--limit-seconds`, the preview
  frames represent that clip's full weight. If frame counts are missing, progress
  advances at pass boundaries and completion. Unavailable or zero total size
  displays as `n/a`.

The estimate describes progress through the input queue. Encoding speed,
detector cost and compression vary, so size does not predict remaining time.

## Examples

Plain dedupe, no ML extra:

```powershell
uv run --locked castlestube-cleanup "D:\Lego Castle\clips" --threshold 5 --max-frames 30 --threads 2 --codec h264 --report
```

Analysis only with YOLO:

```powershell
uv run --locked --extra yolo castlestube-cleanup "D:\Lego Castle\clip.mov" --mode hands --hand-detector yolo --analyze-only --report
```

Center dedupe with protected camera movement:

```powershell
uv run --locked --extra yolo castlestube-cleanup "D:\Lego Castle\clips" --mode hands-dedupe --hand-detector yolo --dedupe-order center --segment-frames 20 --keep-camera-motion --pre-frames 2 --post-frames 2 --codec h264 --report
```
