# Crabtrack plan

Fixed top-down tripod video → tracks, headings and shell size for every crab. Every measurement can be traced back to a saved image.

## Pipeline
1. **Calibration** *(done)*
   - Checkerboard → ground-plane scale in mm. Lens correction when the board is filmed in 3 or more positions.
   - Alternative: a known-length object.
   - North set from the compass needle.
2. **Detection** *(done)*: a YOLO-seg model with two classes, whole crab and back plate.
   - 4 shell keypoints (front, rear, left, right) are derived from the back-plate mask; the claw side is the front.
   - YOLO-pose weights are still accepted; the colour detector remains as a no-training baseline for the tests.
   - Boots, hands and tripod legs appear in training frames as background, so the model learns to ignore them.
3. **Tracking:** a constant-velocity Kalman filter with Hungarian matching, working in world mm. Its parameters are set in the app. An offline pass then joins broken tracks.
   *(Built.)*
4. **Analysis**, per sampling interval:
   - Position: the shell centre in world metres, plus x/y relative to the crab's start point.
   - Body heading (rear→front) and travel direction. These differ because the crabs walk sideways.
   - Heading change and speed.
5. **Measurement:** once per crab, in the frame where it is closest to the image's optical centre (least distortion).
   - Shell width and length from the keypoints.
   - Body length × leg span from the whole-crab mask and a rectangle aligned to the body *(to do)*.
   - Compared with the median over several frames; large differences are flagged.
6. **Proofreading:** one image per crab showing its keypoints, outline and measurements in mm. It is linked from the data table.

## App workflow *(built)*
Start → Setup (video, output folder, calibration frame) → Parameters (video range, detector, Kalman/tracking, analysis, outputs and plots) → Run (progress, live preview, log, cancel) → Results (summary, files, plots) → Viewer.

In the Viewer:
- Play the video with each crab's ID, size and heading drawn on it.
- A side table lists the crabs; each row has a checkbox to show that crab's full path, including crabs that have left the screen.
- Clicking a crab shows its proofread image.

`scripts/make_demo_video.py` builds a synthetic test video from the reference frames.

## Training data (automatic, no hand-clicking)
1. SAM 3 runs locally (`training/sam3_local.py`) with the text prompts "crab" and "crab back" on every Nth frame.
2. Each back plate is paired with its crab (`training/plates.py`), giving size, keypoints and direction.
3. Every kept frame is exported as a YOLO-seg dataset, split into train/val in blocks of consecutive frames (`training/export_seg.py`).
4. A lightweight YOLO-seg model is trained and compared with SAM 3 side by side (`training/train_light.ipynb`, `training/compare_seg.py`).

## Outputs
- `tracks.csv`: one row per crab per sample.
- `crabs.csv`: one row per crab, with sizes, flags and a link to its proofread image.
- `proofread/*.jpg`, `calibration.json`, `run_config.json`.

## Milestones
- [x] 1. Project setup (conda env, package, CLI, tests)
- [x] 2. Calibration, with a desktop app screen
- [x] 3. Auto-labelling (SAM 3) and YOLO-seg training
- [x] 4. Detection and tracking → `tracks.csv` and an overlay video. Detection uses the trained YOLO-seg model.
- [x] 5. Analysis and measurement → `crabs.csv`, proofread images and plots. The leg-span measurement is still to do.
- [x] 6. Full app: workflow pages, run with progress
- [x] 7. Video viewer: crab table, path toggles, proofread panel
- [x] Plug in the trained model and check everything on real video
- [x] 8. README: install and usage
- [x] Review in the viewer: exclude, join, not-a-crab, checked

## Next
- Body length × leg span measurement.
- Heading-change and crowding analysis across recordings (`notebooks/`).
- The checkerboard square size in mm.
- Calibration tip: keep the board clear of objects for a moment, ideally filmed in 3 or more positions. The compass can go on the board separately, just for north.
