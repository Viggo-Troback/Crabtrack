# Crabtrack plan

Fixed top-down tripod video → tracks, headings and shell size for every crab. Every measurement can be traced back to a saved image.

## Pipeline
1. **Calibration** *(done)*
   - Checkerboard → ground-plane scale in mm. Lens correction when the board is filmed in 3 or more positions.
   - Alternative: a known-length object.
   - North set from the compass needle.
2. **Detection:** one YOLO-pose model (`yolo11s-pose`).
   - The box covers the whole crab including legs.
   - 4 shell keypoints: front, rear, left, right.
   - Boots, hands and tripod legs appear in training frames as background, so the model learns to ignore them.
3. **Tracking:** ByteTrack, plus an offline pass that joins broken tracks.
4. **Analysis**, per sampling interval:
   - Position: the shell centre in world metres, plus x/y relative to the crab's start point.
   - Body heading (rear→front) and travel direction. These differ because the crabs walk sideways.
   - Heading change and speed.
5. **Measurement:** once per crab, in the frame where it is closest to the image's optical centre (least distortion).
   - Shell width and length from the keypoints.
   - Body length × leg span from a SAM 2 outline and a rectangle aligned to the body.
   - Compared with the median over several frames; large differences are flagged.
6. **Proofreading:** one image per crab showing its keypoints, outline and measurements in mm. It is linked from the data table.

## Training data (automatic, no hand-clicking)
1. OWLv2 ("red crab") finds boxes, and SAM 2 turns each into a whole-crab mask.
2. A colour and shape filter keeps only masks with a dark shell inside a red body.
3. Keypoints come from fitting an ellipse to the dark shell. The claw side is the front.
4. Ambiguous crabs are painted out of the image. The user does a quick accept/reject pass over overlay images.
5. Train YOLO-pose on these labels. Optionally, pseudo-label more frames with the trained model and retrain.

## Outputs
- `tracks.csv`: one row per crab per sample.
- `crabs.csv`: one row per crab, with sizes, flags and a link to its proofread image.
- `proofread/*.jpg`, `calibration.json`, `run_config.json`.

## Milestones
- [x] 1. Project setup (conda env, package, CLI, tests)
- [x] 2. Calibration, with a desktop app screen
- [ ] 3. Auto-labelling and training. **Waiting for video.**
- [ ] 4. Detection and tracking → `tracks.csv` and an overlay video
- [ ] 5. Analysis and measurement → `crabs.csv` and proofread images
- [ ] 6. Full app: run with progress
- [ ] 7. Review screen: sortable crab table and flagging
- [ ] 8. README: install and usage

## Needed
- Sample video(s), including the calibration part.
- The checkerboard square size in mm.
- Calibration tip: keep the board clear of objects for a moment, ideally filmed in 3 or more positions. The compass can go on the board separately, just for north.
