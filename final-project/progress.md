# CSC173 Deep Computer Vision Project Progress Report

**Student:** Bobeth Jr. B. Maghuyop, 2023-0246  
**Date:** 15 December 2026  
**Repository:** [NightsProject/CSC173 — final-project](https://github.com/NightsProject/CSC173/tree/piano-vision-final-project/final-project)

## 📊 Current Status

| Milestone | Status | Notes |
| --- | --- | --- |
| Dataset Preparation | ✅ Completed | Local preparation and cache repair work; recorded experiment used 99 standard PianoVAM recordings, up to 60 seconds each at 30 fps. Sources and prepared arrays are kept off GitHub. |
| Initial Training | ✅ Completed | Visual one- and three-frame models trained through the local `uv` pipeline with validation onset-F1 early stopping. |
| Baseline Evaluation | ✅ Completed | Visual one-frame held-out test onset F1: **0.726** at ±100 ms. |
| Model Fine-tuning / Hand Guidance | ✅ Completed | One- and three-frame hand-guided variants trained and evaluated; best reported test F1: **0.734** for three frames with hand hints. |
| Android Live-Camera App | ✅ Implemented | Three-frame ONNX inference, camera calibration, hand skeletons, note timeline, recording, and JSON/MusicXML export. |
| On-Device Performance and Accuracy | ⏳ Pending measurement | Demo shows about 30 camera FPS; hand FPS, processed FPS, latency report, and aligned phone note F1 have not been established for that build. |

The repository's `training/` directory is the training path for this course copy. The Android app accepts **three-frame** visual or hand-guided exports. The one-frame models are offline comparison baselines.

## 1. Dataset Progress

- **Source and selection:** [PianoVAM v1.2](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1), standard train and extended-train recordings plus canonical validation and test recordings; special blurry and four-hands recordings excluded.
- **Total sampled frames in the recorded experiment:** **175,959** from **99 recordings**, using up to 60 seconds per recording at 30 fps. The reported local cache occupied about **8.3 GB**.
- **Train/Val/Test split:** **81 / 9 / 9 recordings**, disjoint by recording ID.
- **Classes implemented:** 88 independent pressed/not-pressed key states for MIDI 21–108, including simultaneous notes. The hand-guided model also accepts 88 fingertip proximity values and one hand-presence value.
- **Preprocessing applied:** Four keyboard corner points from metadata rectify a video frame to one **624 × 80 grayscale** keyboard image. TSV onset and physical release times supply key-state labels. Optional PianoVAM hand landmarks are sampled into `fingertips.npy`.
- **Reusability:** `scripts/prepare_dataset.py` lets the user choose recording counts, duration and FPS; it skips valid downloaded MP4, TSV, metadata and optional landmark files. `--repair-existing` rebuilds incomplete selected caches.

**Sample data preview:** The audit code writes `PianoVision/models/cache_audit.png` during a local run. The generated image and dataset files are not committed to GitHub.

## 2. Training Progress

The local [training pipeline](docs/training-guide.md) selects CUDA if available, uses AdamW with a positive-key weighted binary cross-entropy loss, and stops when validation **event onset F1** stops improving (default patience 3). It chooses final press/release thresholds on validation and evaluates the held-out test recordings without adjusting them on test. A fresh run can archive earlier outputs; compatible checkpoints resume.

**Training curves:** A run writes `PianoVision/models/loss_curves.png` and `metrics.json` locally. The curve image and checkpoints are not stored in this repository.

**Current metrics:** These results come from the documented 12 December 60-second-per-recording run. “Best validation F1” is the checkpoint-selection score; the test columns use validation-selected thresholds. The validation and test values are different evaluations.

| Model | Best epoch | Best validation onset F1 | Test precision | Test recall | Test onset F1 (±100 ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| One frame, visual | 3 | 0.643 | 0.771 | 0.686 | 0.726 |
| Three frames, visual | 2 | 0.611 | 0.753 | 0.671 | 0.710 |
| One frame, hand-guided | 8 | 0.633 | 0.727 | 0.734 | 0.731 |
| Three frames, hand-guided | 10 | 0.624 | 0.773 | 0.698 | **0.734** |

Test pitch coverage was **69/88** for every row; 19 pitches did not occur in those test excerpts. Mean matched-note duration errors were 51, 57, 60 and 65 ms in table order. The proposed 0.75 onset-F1 target was not reached on this selection.

The [project presentation + demo](https://youtu.be/6Gi7OL9IWQs) accompanies the [2 min 27 s Android recording](https://drive.google.com/file/d/1VVebMFJetGteDB_Yo2DiW9zm1OqLzs1I/view?usp=drivesdk) of the current live app. The recording's roughly 30 FPS toolbar figure is for **camera frames**, not completed hand detection or note processing. The clip has no exported device measurement report or synchronized ground truth, so no phone F1 is claimed.

## 3. Challenges Encountered & Solutions

| Issue | Status | Resolution or remaining evidence |
| --- | --- | --- |
| Incomplete local `.npy` cache files | ✅ Addressed in code | Manifest and file checks detect damaged recordings; `--repair-existing` rebuilds affected selected caches from reusable source files. |
| False positives away from detected fingertips | ✅ Gate implemented | The hand-guided Android path can require a recent nearby fingertip. Hand-tracking misses still affect the hint and may hide real notes. |
| Hand detection flicker and motion delay | ✅ Mitigation implemented; ⏳ speed unmeasured | CPU MediaPipe uses a cropped playing area and briefly retains the last visible skeleton. The retention does not increase true detector FPS; an exported report is needed. |
| Missing test pitches | ⏳ Coverage limit | Nineteen pitches were absent from the short test excerpts. They cannot be counted as evaluated; further recordings must contain them. |
| Live Android accuracy | ⏳ Pending | Export notes from a filmed performance and align them with ground-truth events from that same performance before calculating phone F1. |

## 4. Next Steps (Before Final Submission)

- [x] Prepare a local reusable cache, train visual and hand-guided variants, and evaluate on held-out recordings.
- [x] Implement live camera transcription, model import, hand overlays, recording, and MusicXML/JSON export.
- [x] Record an Android live-camera demo and document the difference between camera FPS and completed processing FPS.
- [ ] Export a measurement JSON from the current APK and target phone for camera, hand, and processed FPS plus inference and total-analysis latency.
- [ ] Match Android-exported note events with synchronized ground truth from the **same** performance and report on-device onset precision, recall, and F1.
- [ ] Test recordings that actually contain the 19 absent pitches and update the coverage analysis.

The app does not use the microphone, import video, or capture the screen. See the [README](README.md) for installation, methodology, references, and the demo link.
