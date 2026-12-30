# Extract time-lapses from edited episodes

Use this experimental command on a folder of rendered episodes. It preserves
the existing camera choices and the speed of selected clips. All cuts use the
source frame numbers. Audio is ignored. There is no need to reopen old projects,
locate camera originals or install a hand model.

Install uv and FFmpeg with ffprobe on PATH as in the [Windows guide](windows.md).
Run the examples from the repository root in PowerShell.

## Review one episode

```powershell
$episode = "D:\Lego Castle\Episodes\EP03.mp4"
uv run --locked castlestube-extract $episode --export both --overview
```

Look in the `output` folder beside that episode. The original extension stays in
the filename so `EP03.mp4` and `EP03.mov` can coexist.

| File | Contents |
| --- | --- |
| `EP03.mp4_timelapse.mov` | Silent H.264 MOV by default, full source dimensions with padding for odd sizes. |
| `EP03.mp4_timelapse.xml` | One editable video track referencing the original episode. |
| `EP03.mp4_timelapse.json` | Latest selection, settings, duration, detected overlays and exports written in this run. |
| `EP03.mp4_timelapse.analysis.json` | Cached per-frame measurements for filtering again. |

Use `--export video` (default), `--export resolve-xml` or `--export both`.
For a quick first pass, `--analyze-only` writes only the cache and report. Report
ranges use zero-based source frames with an exclusive end. At 30 fps, `[60,90]`
means frames 60 through 89, one second starting at 00:02.

Review a few camera cuts, close-ups, slow pans and shots of finished structures
before processing a season. A high score signals repeated abrupt changes in
different areas of the frame. The detector uses overlapping one-second
windows, checks for cuts and estimates global movement every fifth frame.
It can miss slow builds or include fast, erratic real-time movement. Brief
idle passages can remain. Expect to trim some boundaries.

## Order episodes with any filenames

A folder run accepts arbitrary filenames and only looks in the selected folder.
Use `--recursive` on both `--write-list` and `--episode-list` runs to include
subfolders.

The extractor reads the display orientation from the video, including
quarter-turn rotation metadata. It skips
videos that are taller than wide before analysis and export, even when passed
directly. Landscape and square videos stay eligible regardless of title or
duration. Pass `--include-portrait` to process vertical videos as well. This
filter only affects `castlestube-extract`.

If the filenames do not reflect the episode order, generate a list with the
oldest video first. This optional step only reads metadata and skips portrait
videos by default.

```powershell
$folder = "D:\Lego Castle\Episodes"
$list = Join-Path $folder "year-one.txt"
uv run --locked castlestube-extract $folder --write-list $list --sort timestamp
notepad $list
```

If the list already exists, `--write-list` reports `[SKIP]` and exits
successfully. It preserves any manual edits and skips probing the videos.
To rebuild the list after adding episodes or changing the sort order, run

```powershell
uv run --locked castlestube-extract $folder --write-list $list --sort timestamp --overwrite
```

This replaces the entire list, including manual edits, only after the new
list has been written successfully. If no episodes qualify or a probe fails,
the existing list stays intact. Use a different filename to keep both versions.

`--sort timestamp` uses the container's `creation_time`, then the video stream's
`creation_time`, then the file's last modification time (`file mtime`). The
console shows the UTC timestamp and its source for each entry. Dates without a
time zone are treated as UTC. Equal timestamps are marked `tied` and sorted by
path. Omit `--sort timestamp` for the default path order.

Check re-exports, ties and files marked `file mtime`. Export dates can differ
from publication dates, and copying files can change their modification times.
Move any misplaced lines and remove bonus videos or alternate renders.
Keep one path per line, without quotes or numbers. Paths are relative to the
list file unless absolute. Save as UTF-8.
A folder run rejects duplicates, missing files in scope and paths outside the
input folder. Without `--recursive`, entries in subfolders from a previous list
are skipped but keep their positions in the numbering.

```powershell
uv run --locked castlestube-extract $folder --episode-list $list --export both --overview
uv run --locked castlestube-extract "$folder\Gatehouse final.mp4" --episode-list $list --export both --overwrite
```

The saved line order determines the episode numbers even if timestamps change.
List runs write to `output/ordered/` next to each source, with names such as
`001_Gatehouse final.mp4_timelapse.mov`. Reuse the list for a single-file rerun
to keep its number. Choose the order before rendering. If you reorder the list
later, previously numbered exports stay on disk. A manually added portrait entry
is skipped unless you specify `--include-portrait` and still occupies its number.

## Process a folder and redo just one file

```powershell
uv run --locked castlestube-extract "D:\Lego Castle\Episodes" --workers 2 --threads 4 --overview
uv run --locked castlestube-extract $episode --threshold 0.45 --export both --overwrite
```

Only MP4, MOV, M4V and MKV files directly in the selected folder are processed
by default. Pass `--recursive` to include subfolders. Existing `output` folders
are skipped even in recursive mode. A single-file run addresses
exactly the same exports as the folder run. Each worker handles one episode.
Start with one worker for 4K. `--threads` controls decoder and encoder threads
per worker.

- Already exported files are skipped unless you use `--overwrite`. With
  `--export both`, a missing partner will be created. Use both flags when
  changing settings to refresh the pair together.
- Lower `--threshold` from 0.5 to keep more footage, or raise it to reduce false
  positives. Increase `--min-seconds` from 1 to reject short segments. Increase
  `--bridge-seconds` from 0.5 to span longer pauses within one shot.
- These settings reuse the scan. Video rendering still reads the source.
  Cache identity includes path, size, modification time, measurement version
  and template contents. If you replace a file while preserving its size and
  timestamp, add `--reanalyze` to force a new scan. Combine it with
  `--overwrite` for existing exports.
- An empty selection produces a report and leaves any older exports in place.
  Check the log for `[EMPTY]` before using them. A failed episode returns a
  nonzero batch status and other episodes continue.

## Optional parts overlays

Save a tight crop of a distinctive, unchanging element from a frame at the
episode's native resolution, e.g. a logo or fixed label. Include sharp edges
and contrast. Exclude the changing part image, number and background. The
template must match the scale of the source and still be at least 5 pixels
across each dimension after the longest episode edge is scaled to 320 pixels.
Use separate templates for different layouts or resolutions.

```powershell
$badge = "D:\Lego Castle\parts-label.png"
uv run --locked castlestube-extract $episode --overlay-template $badge --analyze-only
uv run --locked castlestube-extract $episode --overlay-template $badge --exclude-overlays --overwrite --export both
```

The first command reports matches without excluding them. Keep the same template
for the second pass to reuse its scores. `--overlay-threshold` defaults to 0.82.
Raise it if unrelated details match. `--overlay-padding` adds 0.15 seconds on
each side for fades. Exclusion removes the **entire time interval**, including
any building visible beneath the graphic. It can split a selected segment into
shorter pieces. Keep the XML to adjust those cuts in Resolve.

## Export limits

Use progressive, square-pixel, constant-frame-rate episodes. MOV uses the
existing 8-bit SDR pipeline at the source-derived constant frame rate, with
no added portrait rotation. Alternatives include `--codec prores` for large
editing files or `--codec h264_nvenc` on supported NVIDIA systems.

Import the Final Cut Pro 7 XML as a timeline in Resolve. It references the
rendered episode at its current absolute path, preserving access to its original
color data. XML supports integer and standard 1000/1001 rates, uses the video
stream's embedded timecode when available and otherwise assumes a zero start.
Check source timecode and the first cut after import. Changing the episode's
location may require relinking it.
