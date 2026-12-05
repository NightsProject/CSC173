# CSC173 Deep Computer Vision Project Proposal

**Student:** Bobeth Jr. B. Maghuyop, 2023-0246  
**Date:** December 5, 2026  
**Semester:** AY 2026–2027, First Semester

## 1. Project Title

**Real-Time Full-Keyboard Piano Transcription and Sheet-Music Generation from Silent Overhead Video**

## 2. Problem Statement

Audio-based transcription cannot use a piano performance recorded without usable sound. A fixed overhead camera can still show an entire 88-key piano, but recognizing presses must account for narrow black keys, hovering hands, shadows, and simultaneous notes. This project investigates video-only note detection on an Android phone, with both live camera and imported-video input. A practice or documentation tool of this kind may help students who use muted keyboards or headphones generate a reviewable score from the visible performance.

## 3. Objectives

- Map the entire **A0–C8** keyboard (MIDI 21–108) in a single overhead view and display note labels and active-key highlights.
- Train and compare a shared-CNN single-frame baseline and a causal three-frame model that predicts press and release states for all 88 keys, including chords. Use no audio at inference.
- Provide live camera transcription and import of existing silent video in an Android app. Let users import, select, rename, replace, and delete trained ONNX models.
- Record pitches, starts, and releases; display a piano roll and export observed events as JSON and quantized editable MusicXML.
- Report note-onset precision, recall, and F1 within **±100 ms**, mean matched-note duration error, pitch coverage, and Android processing throughput. Targets are **at least 0.75 onset F1** on the selected held-out set and **15 processed frames per second** on the demo device; these are targets and have not yet been measured.

## 4. Dataset Plan

- **Source:** [PianoVAM v1.2](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1), synchronized overhead piano videos with timestamped physical key annotations. Its **CC BY-NC 4.0** conditions apply.
- **Configured starting subset:** 18 train, 4 validation, and 4 test complete recording IDs from the dataset's corrected splits. The default pipeline samples three excerpts totaling 60 seconds at 16 fps from each recording. These counts are a plan for the first run, not completed acquisition.
- **Labels:** Independent pressed/not-pressed state for each of the 88 MIDI pitches, derived from annotated onset and `key_offset` time. Several pitches may be positive simultaneously.
- **Preprocessing:** Rectify the full keyboard using video metadata, extract 32 × 24 grayscale per-key crops, align crops to timestamped labels, and sample transitions and idle keys for training. Keep a recording wholly within one split. Audit how many positive examples and test examples exist for each pitch; report absent pitches and expand the data if needed.
- **Storage:** Download data in Colab to Google Drive during preparation; omit dataset video and trained weights from GitHub.

## 5. Technical Approach

```mermaid
flowchart TD
    A[Full-keyboard silent frames] --> B[Rectification and 88 key crops]
    B --> C[Shared CNN: 1 or 3 causal frames]
    C --> D[88 press probabilities]
    D --> E[Onset and release decoding]
    E --> F[Overlay, piano roll, JSON, MusicXML]
```

- **Model:** A compact shared PyTorch CNN classifies each key crop. The baseline uses the current frame; the temporal variant uses the current and two preceding frames with no future-frame dependency. Press/release hysteresis converts state probabilities to note events, with thresholds chosen on the validation set.
- **Hardware and export:** Run the training notebook on a **Google Colab T4 GPU** using CUDA, then export both models as ONNX. The Android app accepts compatible three-frame models and per-model threshold JSON. Model weights are imported separately; no pretrained detector is bundled in the APK.
- **Keyboard mapping and input:** The Android app rectifies a full overhead view, offers automatic alignment and a four-corner manual fallback, and processes either CameraX frames or an imported video using its video timestamps. It shows active-key and note overlays.
- **Output and evaluation:** Keep observed timestamps in raw JSON. Given a user-supplied tempo and time signature, quantize a copy to a sixteenth-note grid and write MusicXML. Compare both models on the same held-out recordings by onset precision/recall/F1 at ±100 ms, matched-note duration error, and pitch coverage. Benchmark app throughput and latency on an actual Android device.
- **Related work:** [V2N](https://github.com/yonghyunk1m/V2N) demonstrates transcription from piano video. This project's focus is the one-frame versus causal three-frame comparison and an Android full-keyboard workflow with local model management, video import, and editable output.

## 6. Expected Challenges and Mitigations

| Challenge | Mitigation |
| --- | --- |
| Adjacent keys occupy very few pixels in a whole-keyboard frame. | Use fixed overhead framing, perspective correction, high-resolution input, and compact per-key crops. |
| Hands, glare, shadows, and motion blur obscure key motion. | Compare the temporal model with the baseline and test multiple lighting conditions; document errors rather than infer missing notes. |
| Rare pitches and black keys may lack held-out examples. | Share CNN weights across keys, audit pitch coverage, expand the subset when needed, and explicitly report unrepresented pitches. |
| Video and physical key release annotations may differ. | Use corrected metadata and `key_offset` labels; spot-check selected frames against the annotations. |
| Live timing and notation can diverge. | Measure Android throughput/latency, retain raw events, and let users choose the tempo and meter for score quantization. |

**Current state:** Android application and debug APK build pipeline are implemented. The Colab T4 training pipeline is written, but model training and held-out evaluation are pending. See the [project README](README.md) for the implementation and reproduction instructions.
