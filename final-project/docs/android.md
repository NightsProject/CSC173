# Piano Vision Android app

This guide describes the Android application as implemented in the repository. It is a live-camera, silent-piano transcriber for a top-down view of an 88-key keyboard. The application does not listen to audio, import video, or capture the screen. It draws key and hand overlays, records note events, and exports MusicXML or JSON.

The app is a companion to the [training guide](training-guide.md). Training runs on a separate computer; Android loads the exported ONNX model and its matching JSON settings. The APK does **not** contain a trained key model. It does contain the MediaPipe hand-landmarker task.

## 1. Quick start

1. Build and install a test APK as described below. Allow camera access. The app opens in landscape with a full-screen live camera.
2. Open **Models → Import model** and select a *three-frame* exported ONNX model: typically `keynet_3.onnx` or `keynet_hands_3.onnx`.
3. Open **Settings → Import active model thresholds (.json)** and select the corresponding `keynet_3.json` or `keynet_hands_3.json`. Importing the ONNX file alone initially assigns generic thresholds (0.55/0.35), which are not the training-selected values.
4. Position the camera above the entire keyboard with keys visible. Choose **Auto align**, inspect the 88-key overlay, and use **Mark corners** if the alignment is wrong. Manual taps must be **left top → right top → right bottom → left bottom** in the *image*, not the physical room.
5. Play: colored key zones, hand landmarks, and the last 20 seconds of recorded notes appear over the camera. Press **Record** to start a saved performance, then **Stop**. Live analysis can show notes before recording, but exported events come from the recorded interval.
6. Enter BPM and meter, then choose **MusicXML** for an editable score or **Raw JSON** for detected notes with timestamps and left/right/unknown hand attribution.

The model must match the app's exact frame and output shapes. The current camera app loads **three-frame** models; one-frame research models are evaluated in the training pipeline but are not accepted here.

## 2. Screen and controls

The camera occupies the entire screen. Translucent floating controls and a note timeline sit over it. The top toolbar always offers calibration, recording, and separate controls/timeline visibility toggles. Hiding either panel does not stop the camera or inference; their visibility persists across launches. On narrow screens the toolbar uses shorter labels.

| Control | What it does |
| --- | --- |
| Restart camera | Rebinds the back camera after permission, orientation, or camera trouble. |
| Auto align | Estimates the keyboard's four corners; if uncertain, the app asks for manual marking. |
| Mark corners | Calibrates with four image taps in LT, RT, RB, LB order. Recalibration clears old hand positions and resets tracking geometry. |
| Toggle note labels | Switches between all 88 key labels and a less crowded set of octave markers/active notes. |
| Toggle hand skeleton | Shows or hides colored left/right fingertip and skeleton drawing. A hand-guided model still needs hand detection when drawing is hidden. |
| Record / Stop | Starts or ends a note-event recording. Recording needs an imported model and four calibrated corners. |
| Models | Imports, selects, replaces, renames, and deletes app-private ONNX models. |
| Settings | Imports the active model's JSON; shows model details; toggles strict fingertip gating for hand models; chooses ONNX backend, camera analysis resolution, or hand detector input width. |
| Export measurement report | Saves observed speed and timing as JSON through Android's document picker. |
| MusicXML / Raw JSON | Exports the completed performance using Android's document picker. |

The timeline has **left**, **right**, and **unknown** lanes for the latest 20 seconds. Hand attribution is inferred from the hand landmarks near a note. An unknown lane does not imply that the key or note was unknown. Notes can be missed or attributed incorrectly when the camera hides a finger, the detector loses a hand, or hands cross.

## 3. Processing path

| Stage | Code | Role |
| --- | --- | --- |
| Capture and UI | `app/src/main/java/com/nightsproject/pianovision/MainActivity.kt` | CameraX analysis, bitmap conversion, calibration state, parallel hand worker, preview, controls, export. |
| View geometry | `CameraViewport.kt`, `AutoCalibrator.kt` | Maps touch coordinates onto the cropped full-screen camera view; proposes four corners from an image. |
| Keyboard geometry | `Keyboard.kt` | Perspective rectification and 624 × 80 grayscale input covering MIDI 21–108 (A0–C8). |
| Hand landmarks | `HandHints.kt`, `RecentHandObservation.kt` | CPU MediaPipe video tracking for up to two hands; 21 points per hand; five fingertip distances to all keys; brief last-visible retention. |
| Note inference | `PressEngine.kt`, `FingertipGate.kt`, `HandAttribution.kt` | ONNX Runtime, three-frame history, fingertip gate, on/off event decoding and hand attribution. |
| Drawing | `Overlay.kt`, `MainActivity.kt`'s `PianoRoll` | Key labels and states, hand skeleton, timeline lanes. |
| Saved models | `ModelStore.kt` | App-private model files and a selected-model index. |
| Exports and measurements | `MusicXml.kt`, `Metrics.kt` | Quantized editable score, event export, latency and frame-rate summaries. |

The CameraX analyzer uses `STRATEGY_KEEP_ONLY_LATEST`, so old camera frames are dropped instead of queued. It rotates each delivered frame to display orientation. Once aligned, the app rectifies the keyboard to a single 624 × 80 image, builds the temporal frame input, and runs the ONNX session. Meanwhile, a separate worker takes a scaled image around the calibrated keyboard and nearby playing area for MediaPipe. The hand worker accepts only one pending request and records the actual completion rate.

MediaPipe runs on **CPU** in `VIDEO` mode. The app requests up to two hands, uses slightly lower presence/tracking confidence to retain tracking during brief weak frames, and resets the detector when calibration changes. The hand vector contains 88 fingertip-to-key proximity values and one hand-present value, matching the local training pipeline. Each detected hand also contains its 21 screen points and handedness.

The last visible skeleton may be held through an occasional empty result (up to 800 ms from capture and 650 ms from completion), while the note model uses a shorter maximum (500 ms from capture and 350 ms from completion). These are **stale-result limits**, not extra detections. A held skeleton can look behind fast motion; it does not turn 5–8 hand detections per second into 30. When no recent hand data is usable, a hand-guided model gets an all-zero hint. Its optional strict gate rejects notes without a nearby visible fingertip; turning the gate off permits the visual model output when tracking is lost and can raise false positives.

## 4. Model contract

| Item | Required format |
| --- | --- |
| Image tensor | ONNX input `frames`, `[1, 3, 80, 624]` (or dynamic batch), three grayscale times: current and two earlier frames. The 3 is **time**, not RGB. |
| Optional hand tensor | ONNX input `fingertips`, `[1, 89]`; its JSON declares `hand_features: fingertip_proximity_88_presence_v1`. |
| Output | `logits`, `[1, 88]`; index 0 corresponds to MIDI 21. |
| Settings | JSON with `window: 3`, `height: 80`, `width: 624`, supported `representation`, `threshold_on`, `threshold_off`, and matching hand-feature declaration. |
| Recording | ON/OFF threshold hysteresis creates events; the model's validated JSON thresholds should be imported alongside its ONNX file. |

Supported representations are `full_keyboard_624x80_v1` and `full_keyboard_624x80_roi3x3_30fps_v2`. Import does not retrain or resize a mismatched model. The app is currently calibrated for **88 keys**, and its geometry and output size are fixed to that range.

ONNX Runtime supports XNNPACK, NNAPI (Android 10+), or CPU in Settings, with fallback to CPU if the selected backend cannot load the model. These are **ONNX** choices; the MediaPipe hand detector remains CPU-only. XNNPACK uses up to two internal threads to leave CPU time for hand tracking. The app does not force camera capture to 30 FPS: it displays what the device delivers.

## 5. Build and install

Requirements: JDK 17, Android SDK 35, Gradle 8.11.1, and an Android device with a back camera running Android 8.0 (API 26) or later. Android Gradle Plugin is 8.9.2 and Kotlin is 2.1.20. Open `android/` in Android Studio and sync, or from that directory run:

```bash
gradle :app:testDebugUnitTest :app:assembleDebug :app:assembleRelease
```

The build downloads `hand_landmarker.task` into app assets and verifies its pinned SHA-256. The task is roughly 7.8 MB. An already valid local file is reused. Build output paths:

- `android/app/build/outputs/apk/debug/app-debug.apk`
- `android/app/build/outputs/apk/release/app-release.apk`

The [APK build workflow](../../.github/workflows/piano-vision-android.yml) runs the Android unit tests and builds both APK variants when the Android project or workflow changes in a pull request or on `main`. You can also start it manually from GitHub Actions. Open the workflow run and download the `piano-vision-debug-apk` or `piano-vision-release-test-apk` artifact. The release-mode APK uses the CI debug signing key; both variants are for testing, not store publication. A different signing key may require uninstalling the earlier APK before installation, which removes its app-private saved models.

The only Android runtime permission is camera. Saved ONNX models remain in app-private storage. MusicXML, raw note JSON, and performance reports are written to locations chosen through Android's document picker. There is no audio permission or upload path.

## 6. Performance measurement

Open the **Measurement** panel after alignment and playback, or export its JSON report. Test under steady lighting with the same keyboard position, model, and recording duration.

| Metric | Meaning |
| --- | --- |
| Camera FPS | Rate of image frames delivered to the analyzer, not necessarily the sensor's maximum setting. |
| Processed FPS | Rate of completed keyboard/model analyses over wall-clock time when aligned and a model is ready. |
| Hand FPS | Completed MediaPipe hand detections per second. A held or drawn skeleton does not increase it. |
| Last hand inference | Time spent in the hand-detection call, excluding all camera and display work. |
| ONNX inference mean/p95 | Runtime of the key model; p95 summarizes the most recent samples. |
| Analysis mean/p95 | The keyboard crop plus model and decoding path. |
| Detected / shown hands | Current detector result versus a possibly briefly held visible result. |
| Fingertip-near keys | Keys with a sufficiently close tracked fingertip, not necessarily pressed keys. |

Camera, processed, and hand FPS are different. For delayed hand motion, compare **Hand FPS** and **Last hand inference**, then try Settings → **Hand detector input size** at 480 and 320 px versus 640 px. Smaller inputs may improve speed but lose small fingertips. Camera analysis resolution offers 640 × 360, 960 × 540 (default), and 1280 × 720. Recalibrate after a change. Use the same scene to compare settings. The actual rate depends on CPU speed, thermal throttling, lighting, hand size in frame, and contention with ONNX inference. A target of 30 FPS is not guaranteed.

## 7. Common problems

| Symptom | Check |
| --- | --- |
| Black preview or no permission | Grant camera access; use **Restart camera**. The app does not accept imported videos. |
| Record refuses to start | Import a compatible three-frame ONNX model and align all four keyboard corners first. |
| Model input error | Verify ONNX `frames` is `[1,3,80,624]`, optional `fingertips` is `[1,89]`, and `logits` is `[1,88]`. Do not import the single-frame model. |
| Many false positives | Import the matching validation-selected JSON thresholds; check alignment and the strict fingertip gate. A hand-guided model still relies on fingertip detection. |
| Hands blink or lag | Check **Hand FPS**, last inference time, and detected versus shown hand counts. Try 480 px, improve lighting and hand size, and keep both hands inside the playing area. The brief visual hold masks gaps but cannot follow a fast octave jump on its own. |
| Wrong left/right lane | Check camera orientation and whether hands cross or occlude each other. Hand attribution is approximate. |
| Exported score differs from raw timing | MusicXML snaps durations to sixteenth notes at the chosen BPM, splits MIDI 60 into treble/bass parts, assigns voices for overlap, and ties across bars. Raw JSON retains seconds and detected hand attribution. |

## 8. How to capture an honest app demo

The current APK cannot open an MP4. For an **actual APK screen recording with a PianoVAM video**, install the APK on an Android device, show the selected PianoVAM MP4 full-screen on another display, point the phone camera at that display, align the visible keyboard, import the ONNX/JSON pair, start recording, and capture the phone screen. This tests the camera path, though filming a display introduces glare, scaling, refresh artifacts, and timing changes; it is not the held-out test score.

Android's built-in screen recorder can capture the UI. With a connected device and Android Debug Bridge, one reproducible capture command is:

```bash
adb shell screenrecord --time-limit 180 /sdcard/piano-vision-demo.mp4
adb pull /sdcard/piano-vision-demo.mp4 .
```

Start the command before calibration, and stop it after opening the measurement panel and showing the recorded timeline. Keep the source MP4 title and model/settings names in the demo description. Never call an edited preview or a Python-only replay an APK screen recording. If using an emulator, its camera must actually receive the source video; copying an MP4 into emulator storage is insufficient because this app has no import-video path.

## 9. Current limits and next work

- The 88-key top-down geometry, exact ONNX shapes, and three-frame model are fixed. Other keyboard layouts require geometry and model changes.
- MediaPipe runs as a second CPU model. If it completes at only 5–8 FPS, quick octave jumps can outrun landmarks despite a smooth camera view. Optical flow between detector results is a possible follow-up, but needs confidence checks before tracked fingertips can gate notes.
- Hand positions are a spatial prior; fingertip proximity alone does not prove a key is physically pressed. Occlusion, poor lighting, display glare, and incorrect corners affect both the hand and key models.
- The APK's live metrics measure on-device timing. Training/test onset F1 comes from separately labeled PianoVAM splits and cannot be inferred from the live timeline.
