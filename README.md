# Crabtrack

An end to end pipeline for crab migration pattern analysis.

## About
<!-- What problem does this project solve? Who is it for? -->

## Features

### Calibration
If using a grid - The calibration automatically sets up real world units and image distortion.

UI option - add the length of an in camera object lying on the ground and use that as real world units.

A north direction can also be added if needed.

### Tracking
Instance detection gives each crab an ID. Through the ID the size, path and other data is coupled.

### Crab analysis
Each crabs backshell is segmented and measured to give a proxy of the age of the crab.
The torso-anterior axis is detected per sampling size and used for heading, The change of heading direction is recorded for future analysis.
Each path is recorded based on the center of the crab. (how should this be done? maybe: [[offset][coordinate relative to begginning point as (0,0)][heading at the point]])

General thoughts for claude:
IM thinking we segment the crab size at the point that it is closest to the center of its path as the distortion should be minimal. Ofc only do this once.
How should we do the tracking/instance segmentation? We could use SAM or something but that feels overkill? HWat is lightweight? maybe YOLO?



The change of 
- <!-- Feature 1 -->
- <!-- Feature 2 -->
- <!-- Feature 3 -->

## Getting Started
Start the UI and open a video file for analysis through finder.
Choose folder for the output file with the crab data. 

### Prerequisites
Conda env file
<!-- What needs to be installed first? -->

### Installation

```bash
# Add installation steps here
```

### Usage

```bash
# Add usage examples here
```

## Project Structure

```
src/crabtrack/     the app and pipeline (calibration, detection, tracking, analysis, export, ui)
tests/             pytest suite
scripts/           helper scripts (e.g. the synthetic demo video)
training/          SAM 3 auto-labelling and YOLO-seg training (notebooks + helpers)
notebooks/         analysis notebooks (e.g. heading vs. crowding)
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

- [ ] <!-- Planned item -->

## Contributing

<!-- How can others contribute? -->

## License

<!-- e.g. MIT, Apache-2.0, or "All rights reserved" -->
