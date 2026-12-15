# CSC173 Deep Computer Vision Project Proposal

**Student:** Bobeth Jr. B. Maghuyop, 2023-0246  
**Date:** December 5, 2026 (updated December 15, 2026)  
**Semester:** AY 2026–2027, First Semester

## 1. Project Title

**Real-Time Full-Keyboard Piano Transcription and Sheet-Music Generation from Silent Overhead Video**

## 2. Problem Statement

Audio-based transcription cannot use a piano performance recorded without usable sound. A fixed overhead camera can show an entire 88-key piano, but recognizing presses must account for narrow black keys, hovering hands, shadows, and simultaneous notes. Piano Vision studies video-only note detection on an Android phone using its live rear camera. A practice or documentation tool of this kind may help students who use muted keyboards or headphones generate a reviewable score from the visible performance.

## 3. Objectives

- Map the entire **A0–C8** keyboard (MIDI 21–108) in a single overhead view; display note labels and active-key highlights.
- Train and compare a single-frame baseline and causal three-frame model that predict 88 key states, including chords, without audio at inference. Examine an optional fingertip-guided variant separately.
- Transcribe from a live Android camera with automatic alignment or four-corner calibration and locally imported ONNX models. Display a left/right hand timeline and measured camera, hand, and processing rates.
- Record pitches, starts, and releases; export observed events as JSON and quantized editable MusicXML.
- Report onset precision, recall, and F1 within **±100 ms**, mean matched-note duration error, pitch coverage, and measured phone throughput. The proposed targets are **0.75 onset F1** and **15 processed frames per second**; see [progress.md](progress.md) for dated measurements rather than treating targets as results.

## 4. Dataset Plan

- **Source:** [PianoVAM v1.2](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1), synchronized overhead piano videos, physical key annotations, and four keyboard corner points in metadata. Its **CC BY-NC 4.0** conditions apply.
- **Selection:** Use standard train and extended-train recordings for training, and the canonical validation and test splits for evaluation. Exclude special blurry and four-hands recordings. Preparation can use all standard recordings or configurable counts and duration per recording. Keep every recording wholly within one split.
- **Labels and preprocessing:** Derive independent pressed states for all 88 pitches from note onset and physical release (`key_offset`). Rectify the keyboard using four corners, sample normally at **30 fps**, and cache each frame as one **624 × 80** whole-keyboard grayscale image. Report positive-key counts, onset agreement, and absent pitches for each split.
- **Storage:** A local download/cache script reuses existing MP4, TSV, and metadata files. The standalone Colab notebook can consume an uploaded cache from Google Drive or prepare its own. Dataset video, cached arrays, and model weights are excluded from GitHub.

## 5. Technical Approach

```mermaid
flowchart TD
    A[Silent overhead frames] --> B[Four-corner full-keyboard rectification]
    B --> C[One- or three-frame KeyNet]
    C --> D[88 key-state probabilities]
    D --> E[Hysteresis and note events]
    E --> F[Live overlay, hand timeline, JSON, MusicXML]
```

- **Model:** A compact PyTorch model shares features across keys and samples two local 3 × 3 regions per key from the full image. The temporal variant uses only the current and two previous frames. An optional hand-guided model adds an 89-value fingertip input based on MediaPipe tracks. Compare it with the visual baseline on matched recordings.
- **Training and export:** Run the standalone T4 Colab notebook or the `uv` local training pipeline on an available GPU. Stop on validation onset F1 with patience rather than a fixed epoch count, select decoding thresholds on validation, evaluate test once per model, and export/verify ONNX. The phone imports the trained model and matching threshold JSON.
- **Android input:** The live rear-camera app rectifies the full keyboard, offers auto alignment or manual corner marking, and draws hand skeletons and active notes. It shows measured FPS without forcing a camera frame rate. Video-file import and screen capture are outside the current app scope.
- **Output and evaluation:** Preserve raw note times in JSON. Quantize a separate score using the chosen tempo and meter and write MusicXML. Evaluate by held-out recording with event F1 at ±100 ms, matched-note duration error, and pitch coverage. Benchmark phone camera, hand detector, and completed processing separately.
- **Related work:** [V2N](https://github.com/yonghyunk1m/V2N) studies transcription from piano video. This project emphasizes a full-keyboard causal comparison, an optional hand cue, and a live Android workflow with editable output.

## 6. Challenges and Mitigations

| Challenge | Mitigation |
| --- | --- |
| Narrow adjacent keys in a whole-keyboard frame | Fixed overhead framing, perspective correction, and learned shared key features |
| Hands, glare, shadows, and blur obscure motion | Compare temporal and fingertip-guided models, measure failure cases, and avoid inferring certainty from the overlay alone |
| Rare pitches and black keys have little held-out evidence | Audit and report pitch coverage, use all standard recordings where practical, and keep validation/test disjoint |
| Video and physical key annotations may not align perfectly | Check label timing and recording-level frame/onset agreement |
| Live hand tracking and note processing may lag | Display each measured rate and latency; compare CPU hand input sizes on the target phone |

**Current state:** The training, ONNX export, live-camera Android application, and demo are implemented. Held-out offline results and observations from the phone demo appear in the [progress report](progress.md). Measured phone note F1 and reliable hand/processing throughput remain to be evaluated.
