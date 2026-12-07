# Crabtrack

An end-to-end pipeline for analysing crab migration patterns from top-down video.

![Crabtrack overlay on a high-density stretch of video: each crab has an ID, carapace width, heading arrow, shell outline and body mask](docs/media/high_density.gif)

*Six seconds from a high-density recording. Each crab is labelled with ID, carapace width (mm) and heading (°). The arrow is the body heading; outlines show the YOLO-seg crab and back-plate masks.*

## About

Crabtrack takes video from a fixed, top-down tripod camera and produces data for every crab in it:
- its track
- its body heading and travel direction
- its speed
- its shell (carapace) size

Positions and sizes are in real-world units and aligned to north. Every measurement can be traced back to a saved image, so outliers can be checked by eye.

It is a desktop app (PySide6), with a command-line tool for calibration. Detection uses a YOLO segmentation model trained on labels made automatically with SAM 3.

## Features

### Calibration
- **Checkerboard:** gives the ground-plane scale in mm from a board lying on the ground. Filming the board in 3 or more positions also corrects lens distortion.
- **Manual scale:** draw a line along an object of known length lying on the ground. This gives scale only, and assumes negligible distortion.
- **North:** optionally, mark a compass needle so that every heading and map is north-aligned.

### Detection
- A trained YOLO-seg model gives two masks for each crab: the whole crab and its back plate (carapace).
- Four shell keypoints (front, rear, left, right) are derived from the back-plate mask.
- The front is the side with the claws: the limb mass is concentrated in a narrow cone along the body axis.
- A colour-based detector is included as a baseline that needs no training. It is used by the tests.

### Tracking
- A constant-velocity Kalman filter with Hungarian assignment gives each crab an ID. It works in world mm, so the matching gate is a physical distance.
- An offline pass joins track fragments when a crab was lost for a moment. Very short tracks are dropped.

### Analysis
Each track is smoothed and resampled at a fixed interval. Each sample has:
- the position in metres, both absolute and relative to the crab's start point
- the body heading (rear → front) and the travel direction (these differ because crabs walk sideways)
- the heading change and the speed

Front/rear flips on uncertain frames are corrected using the running heading.

### Measurement
- Each crab is measured once, in the usable frame closest to the optical centre (least distortion).
- This gives the carapace width and length in mm.
- The result is compared with the median over the best frames. The crab is flagged as `size_unstable`, `few_frames` or `no_clean_frame` when something looks off.

### Review
In the viewer you can play the video with every crab's ID, heading and size drawn on it, and show each crab's full path. You can also:
- exclude crabs, one by one or all crabs with a given flag
- mark a false detection as **Not a crab**
- **join** two tracks that are the same crab: either the tracker lost it, or a partly hidden crab was split into two pieces
- mark crabs as checked

Every decision is stored in `review.json` and can be undone. Saving re-analyses joined crabs and rewrites the outputs.

## Getting Started

### Prerequisites
- [Conda](https://docs.conda.io/) (Miniconda is enough)
- Python 3.11. The environment file installs it.
- Trained YOLO-seg weights for detection. The current model ships with the repo as `best.pt` (in the project root). To train your own, see [Training a detector](#training-a-detector).

### Installation

```bash
git clone <repo-url> Crabtrack
cd Crabtrack
conda env create -f environment.yml   # installs crabtrack in editable mode, with pytest
conda activate crabtrack
```

Auto-labelling needs some extra dependencies:

```bash
pip install -e ".[autolabel]"
```

### Usage

#### Desktop app

```bash
conda activate crabtrack
crabtrack gui                 # or: crabtrack gui path/to/video.mp4
```

Or without activating the environment:

```bash
conda run -n crabtrack crabtrack gui
```

The app walks through **Start → Setup → Parameters → Run → Results → Viewer**:

1. **Start:** begin a new analysis, or open earlier results.
2. **Setup:** choose the video and the output folder, then calibrate on a frame (checkerboard or manual line, plus optional north).
3. **Parameters:** set these, then start the run:
   - the video range and frame step
   - the detector and its weights
   - the tracker and stitching settings
   - the sampling interval
   - the outputs and plots to write
4. **Run:** shows progress, a live preview and a log. The run can be cancelled.
5. **Results:** a summary, the output files and the plots.
6. **Viewer:** the annotated playback and the review described [above](#review).

#### Calibration from the command line

```bash
# Checkerboard (pattern = inner corners; auto-detected if omitted)
crabtrack calibrate video.mp4 --frame 0 --square-mm 25 --pattern 9x6 \
    --extra-frames 120 240 --north "500,600;500,400" -o calibration.json

# Manual: a known-length object, given by its two end points in pixels
crabtrack calibrate frame.png --manual "100,200;400,200" --length-mm 300 -o calibration.json
```

#### Outputs

Each run writes a results folder:

| File | Contents |
|---|---|
| `crabs.csv` | One row per crab: measurement frame, carapace width/length (mm), median width, flags, proofread image |
| `tracks.csv` | One row per crab per sample: time, position (m), relative position, body heading, travel direction, heading change, speed |
| `observations.parquet` | Every raw detection per frame |
| `proofread/crab_XXXX.jpg` | Per-crab image showing exactly what was measured |
| `plots/` | Trajectory map, direction rose, size and speed histograms, size vs speed |
| `overlay.mp4` | Optional annotated video |
| `run_config.json`, `calibration.json`, `results.json` | The settings and calibration used, and a run summary |
| `review.json`, `excluded_crabs.csv` | Review decisions, written once the review is saved |

### Training a detector

The notebooks in `training/` build a segmentation model without hand labelling:

1. **`prepair_data.ipynb`:** runs SAM 3 locally (Apple Silicon/MPS or CPU) with the text prompts `"crab"` and `"crab back"` on every Nth frame. It then pairs each back plate with its crab, derives the keypoints and direction, and exports a YOLO-seg dataset to `data/training/yolo_dataset/`. Train/val are split in blocks of consecutive frames, so that near-duplicate frames don't leak into val.
2. **`train_light.ipynb`:** trains a lightweight YOLO-seg model. It then compares the model against SAM 3 side by side on a video (IoU of the crab and plate masks) and writes `data/training/runs/<run>/weights/best.pt`.

The app uses `best.pt` in the project root by default. To switch models, choose another file under **Parameters → Detection** (the **Default** button switches back), or copy a new model over `best.pt` to make it the new default.

The bundled `best.pt` is the `crab_seg_bucket` run. It was fine-tuned from the general field model on the bucket dataset (100 epochs, imgsz 960) and reached a mask mAP50-95 of 0.89 on that dataset's val split.

### Tests

```bash
python scripts/make_demo_video.py   # synthetic demo video + ground truth -> data/demo/
pytest
```

The demo video is built from `docs/reference/` (crabs cut out and animated over an inpainted background, with a checkerboard in the first second).

## Project Structure

```
src/crabtrack/     the app and pipeline
  calibration/       checkerboard, manual scale, calibration model
  detection/         YOLO-seg, YOLO-pose and colour-baseline detectors
  tracking/          Kalman tracker and offline track stitching
  analysis/          trajectories, headings, carapace measurement
  pipeline/          run config, headless runner, results loading, review
  export/            overlay drawing, plots, proofread images
  ui/                PySide6 desktop app
  cli.py             `crabtrack` command
best.pt            current trained YOLO-seg model (the default weights)
tests/             pytest suite
scripts/           helper scripts (e.g. the synthetic demo video)
training/          SAM 3 auto-labelling and YOLO-seg training (notebooks + helpers)
notebooks/         analysis notebooks (e.g. heading vs. crowding, heatmaps)
docs/              project plan and reference images
data/              all data, not in git:
  projects/<recording>/          one folder per recording
    calibration.json
    crabtrack/                   Crabtrack results for the full video
    <clip>/                      a clip: video, crabtrack/ results, sam3/ labels
  training/
    yolo_dataset/                exported SAM 3 labels (YOLO-seg format)
    runs/<run>/weights/best.pt   trained models
  demo/                          synthetic demo video for the tests
```

## Roadmap

- [x] Calibration (checkerboard, manual, north)
- [x] Kalman tracking and track stitching
- [x] Desktop app with run, results and viewer
- [x] Reversible review (exclude, join, not-a-crab, checked)
- [x] SAM 3 auto-labelling and YOLO-seg training
- [ ] Body length × leg span from the whole-crab outline
- [ ] Analysis of heading changes and crowding effects across recordings

## Contributing

Run `pytest` before committing. Keep data, videos and model weights out of git: they belong under `data/`.

## License

Crabtrack's own code is released under the [MIT License](LICENSE).

Detection depends on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0, and Ultralytics treats models trained with it as covered too. If you distribute or host Crabtrack together with Ultralytics or a trained model, AGPL-3.0 applies to that combination. The SAM 3 auto-labelling in `training/` is covered by Meta's SAM License.
