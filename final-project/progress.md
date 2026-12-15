# Piano Vision — progress report

**Course:** CSC173 Deep Computer Vision  
**Student:** Bobeth Jr. B. Maghuyop (2023-0246)  
**Updated:** 15 December 2026

## Current implementation

Piano Vision reads the **entire 88-key keyboard** from a silent overhead camera. The app straightens the keyboard into one **624 × 80** grayscale image and sends the current and two preceding frames to an ONNX key-state model. Its output covers MIDI pitches **21–108**. On/off hysteresis converts 88 probabilities into notes; recording captures event timestamps and left/right/unknown hand attribution. The microphone is unused.

| Component | Implemented behavior |
| --- | --- |
| Dataset preparation | `scripts/prepare_dataset.py` downloads PianoVAM MP4s, TSV note labels, four metadata corner points, and optional Handskeleton JSON. It selects counts per split, seconds per recording, and sample FPS; reuses valid sources and caches; and repairs selected damaged recordings. Standard train plus extended-train recordings form the training pool. Validation/test recordings stay separate; special blurry and four-hands recordings are excluded. |
| Training | The local `training/` project runs with `uv`, selects CUDA when available, and reads the existing `PianoVision/data/` cache. It audits labels, trains one- and three-frame visual or hand-guided models, stops on validation onset F1 with patience 3, selects thresholds on validation, evaluates held-out test recordings, and exports verified ONNX and settings JSON. Checkpoints can resume; `--fresh` archives previous outputs. |
| Hand input | With `--hands`, the model receives an 89-element vector: proximity to each of 88 keys plus a hand-present flag. The Android app uses CPU MediaPipe landmarks for the same hint and can require a recent nearby fingertip before accepting a press. |
| Live Android app | A full-screen CameraX rear-camera view with automatic alignment or four-corner manual calibration, translucent controls, independently toggled timeline, active key labels, and colored hand skeletons/fingertips. It accepts **three-frame** visual or hand-guided models and matching thresholds, and manages imported models locally. |
| Output and measurement | **Record/Stop** captures note events; exports raw JSON or quantized MusicXML. The measurement panel and JSON export report delivered camera, hand-tracking, and processed FPS, inference latency, and analysis latency. The app does not perform live accuracy scoring against ground truth. |
| Demo | [Android live-camera recording](https://drive.google.com/file/d/1VVebMFJetGteDB_Yo2DiW9zm1OqLzs1I/view?usp=drivesdk) and a separate [offline Python replay utility](docs/demo.md). The replay is not an APK capture. |

The app uses a **three-frame** `frames [1,3,80,624]` input and optional `fingertips [1,89]`, returning `logits [1,88]`. The one-frame models are evaluated offline; the Android importer requires the three-frame shape. The app does not import video or capture the screen.

## Offline held-out evaluation

The recorded run used **99 standard PianoVAM recordings**: 81 train, 9 validation, and 9 test, with up to **60 seconds at 30 sampled FPS** per recording. It produced **175,959 sampled frames**. Each test recording was held out from training. Thresholds were selected on validation and applied unchanged to test. The table records the results saved by the 12 December runs in `PianoVision/models/metrics.json`; it is not an Android accuracy measurement.

| Model | Test onset precision | Recall | F1 (±100 ms) | Mean matched duration error | Test pitches represented |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single frame, visual | 0.771 | 0.686 | 0.726 | 51 ms | 69/88 |
| Three frames, visual | 0.753 | 0.671 | 0.710 | 57 ms | 69/88 |
| Single frame, hand-guided | 0.727 | 0.734 | 0.731 | 60 ms | 69/88 |
| Three frames, hand-guided | 0.773 | 0.698 | **0.734** | 65 ms | 69/88 |

Adding the fingertip hint raised three-frame test F1 from **0.710 to 0.734** on this run. The hand-guided three-frame and single-frame scores differ by **0.003**, so the result does not establish a consistent temporal advantage. **Nineteen pitches were absent from these test excerpts** and were not assessed. None of the four models met the proposed **0.75 onset-F1** target on this selection.

## Android observations and evidence limits

The [2 min 27 s live-camera recording](https://drive.google.com/file/d/1VVebMFJetGteDB_Yo2DiW9zm1OqLzs1I/view?usp=drivesdk) shows calibration, two colored hand skeletons, active keys, recording, and left/right timeline lanes. Its toolbar reads about **30 camera FPS**. No exported measurement JSON or synchronized ground-truth annotation accompanies that clip, so **hand FPS, completed processing FPS, latency, and on-device note F1 have not been established for that run**. The visible skeleton may be held briefly after a missed MediaPipe result; a held drawing is not a new detection.

The current app exposes ONNX XNNPACK, NNAPI (Android 10+), and CPU choices with CPU fallback. MediaPipe hand tracking itself runs on CPU, in video mode, using a cropped area around the keyboard; the app lets the user select hand input width and camera analysis resolution. The camera rate is displayed, not forced.

## Remaining measurements

- Export a measurement JSON from the current APK on the target phone and record the camera, hand, and completed processing rates alongside latency, model, build type, input width, and resolution.
- For on-device accuracy, align exported note events to ground truth from the **same recorded performance** and compute same-pitch onset matching offline. No on-device F1 is claimed yet.
- Evaluate absent pitches with recordings that actually contain them. Glare, blur, occlusion, lost fingertip tracks, and uncertain keyboard alignment remain practical limits. The score does not infer pedal or velocity.
