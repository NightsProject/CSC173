# Piano Vision: Silent Full-Keyboard Transcription

**CSC173 Intelligent Systems Final Project**  
*Mindanao State University – Iligan Institute of Technology*  
**Student:** Bobeth Jr. B. Maghuyop, 2023-0246  
**Semester:** AY 2026–2027, First Semester

## Abstract

Piano performances captured without usable audio are difficult to transcribe with conventional sound-based tools. Piano Vision explores whether an overhead video of the *entire* 88-key keyboard can identify simultaneous key presses and releases, then produce an editable music score. Its training pipeline uses PianoVAM videos and timestamped key annotations to create aligned grayscale crops for MIDI pitches 21–108. A shared compact convolutional classifier is trained in two configurations: a single-frame baseline and a causal three-frame model that can use recent visual motion without looking ahead. The Google Colab notebook requires a T4 GPU, evaluates both configurations by held-out recording, and exports the three-frame model to ONNX. An Android application supports a live rear-camera view and imported silent video, keyboard calibration and note overlays, a piano roll, and MusicXML and raw event exports. Users can import, select, rename, replace, and delete locally stored models. The application and automated debug APK build exist; dataset preparation, T4 training, held-out accuracy measurements, and on-device speed validation remain to be completed. The intended evaluation reports note-onset F1 within ±100 ms, duration error, pitch coverage, and mobile throughput. No accuracy or speed result is claimed yet.

## Contents

- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments and Results](#experiments-and-results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation and Reproduction](#installation-and-reproduction)
- [References](#references)

## Introduction

### Problem statement

An overhead recording can show piano key motion even when its audio is muted or unavailable. Transcribing that video requires identifying all 88 key positions, distinguishing a press from a hovering finger or a shadow, tracking overlapping notes, and turning the observed times into readable notation. This project targets a fixed, full-keyboard overhead view of a physical 88-key piano, including black keys and both extreme registers.

### Objectives

1. Calibrate and label the full A0–C8 keyboard in Android, using automatic alignment or four manually marked corners.
2. Compare a one-frame visual baseline with a causal three-frame key-state model trained on a Colab T4.
3. Support live camera input and silent video import, showing active keys and capturing note starts and releases without audio inference.
4. Export raw note events as JSON and an editable, tempo-quantized MusicXML score.
5. Evaluate onset precision, recall, and F1, note-duration error, pitch coverage, and on-device processing rate before claiming transcription performance.

[Project proposal](proposal.md) · [Private implementation repository](https://github.com/NightsProject/pianio-vision) (access required)

## Related Work

[PianoVAM](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1) supplies synchronized overhead piano video and note annotations used for this experiment. [V2N](https://github.com/yonghyunk1m/V2N) is prior work on transcription from piano video; this project does not claim video-only transcription as a new idea. The project-specific comparison is a shared small key classifier with one versus three causal frames, integrated with an Android full-keyboard overlay, local model management, video import, and editable score export. These contributions are implementation goals and must be assessed with measured results.

## Methodology

### Dataset and preprocessing

The reproducible starting configuration requests **18 training, 4 validation, and 4 test recordings** from PianoVAM v1.2, using its corrected recording splits. These are *configured counts*, not a claim that data has already been downloaded. Each recording stays in one split. The default samples three excerpts totaling 60 seconds at 16 frames per second; these excerpts do not represent every frame of the complete recording. Keyboard coordinates rectify the video, and each sampled frame yields 88 grayscale key crops of 32 × 24 pixels. Ground-truth pressed states use annotated onsets and physical `key_offset` times; more than one key may be active. Training sampling includes press transitions and reduces the overwhelming number of idle negative keys. Validation and test inference process their retained frames without this negative-key sampling.

The standalone Colab notebook contains preparation, model definitions, sanity checks, training, held-out evaluation, result tables and plots, and ONNX verification in its cells. It writes prepared arrays and model outputs to Google Drive. Dataset videos and trained weights are excluded from the source repository. Pitch coverage must be checked after data preparation; unrepresented test pitches must be reported.

### Architecture and decoding

```mermaid
flowchart TD
    A[Overhead camera or silent video] --> B[Rectified 88-key crops]
    B --> C[Shared CNN: one or three frames]
    C --> D[Per-key press probabilities]
    D --> E[Thresholds and note events]
    E --> F[Overlay, piano roll, JSON, MusicXML]
```

The baseline takes one crop per key. The temporal model takes the current crop and two preceding crops, with no future frames. Both use the same compact CNN design and predict each key independently. Validation recordings select press and release hysteresis thresholds; the selected settings are then applied to held-out test recordings. The Android app imports a compatible **three-frame ONNX** file and optional matching JSON threshold configuration. MusicXML rounds observed timestamps to a sixteenth-note grid at a user-supplied tempo and meter; the JSON export retains the observed event times.

| Training setting | Current pipeline default |
| --- | --- |
| Hardware | Google Colab T4 GPU, CUDA required |
| Framework | PyTorch; ONNX export for Android |
| Epochs / batch size | 5 / 256 |
| Optimizer / learning rate | AdamW / 0.001 |
| Input / temporal windows | 32 × 24 grayscale key crops / 1 or 3 frames |
| Sampling | 16 fps; 60 seconds across three excerpts per recording |
| Model selection | Lowest validation loss; thresholds selected by validation onset F1 |

## Experiments and Results

The code builds and automated source checks have run, and a [debug APK prerelease](https://github.com/NightsProject/pianio-vision/releases) is available to users with private repository access. **The dataset preparation and training have not been run for this report.** Therefore, neither held-out model scores nor phone inference speed are available.

| Measurement | Single-frame baseline | Three-frame model |
| --- | --- | --- |
| Onset precision / recall / F1 (±100 ms) | Pending T4 run | Pending T4 run |
| Mean matched-note duration error | Pending T4 run | Pending T4 run |
| Represented / missing test pitches | Pending dataset audit | Pending dataset audit |
| Android processing rate and overlay latency | Not integrated into Android | Pending device benchmark |

The **0.75 onset F1** and **15 processed frames per second** figures in the proposal are targets, not observed results. Add actual curves, qualitative examples, failure cases, and a demo after running the notebook and testing a phone with a full overhead keyboard view.

## Discussion

Weight sharing across the 88 key crops keeps the classifier small, and the three-frame input can use recent changes while remaining usable in live mode. The current subset of short excerpts may miss rare pitches; visible key positions, lighting, occlusion, and a phone's camera resolution can all affect predictions. Manual calibration is available if automatic alignment is uncertain. The score does not infer pedal, velocity, or expressive dynamics. Success on an APK build verifies packaging, not transcription accuracy.

## Ethical Considerations

PianoVAM is published under **CC BY-NC 4.0**; its videos and derived weights should be handled within the applicable license. Camera frames can include hands and surrounding personal details, so recordings should be obtained with the performer's consent and stored appropriately. The Android app requests camera access for live input and does not request microphone access. Incomplete coverage of black keys, the lowest and highest pitches, or different piano and lighting conditions must be disclosed with the final results.

## Conclusion

The current deliverables are an Android source application, an automated debug APK build, and a Colab T4 pipeline that prepares PianoVAM recordings, trains two visual models, evaluates them, and exports ONNX. The central empirical claim remains open until the pipeline is executed and held-out recordings and a real Android device are measured. The next step is to train, audit per-pitch coverage, import the resulting model on the phone, and document accuracy and failure cases.

## Installation and Reproduction

The source and notebook are in the [private implementation repository](https://github.com/NightsProject/pianio-vision). Access to it is required for the following steps.

1. Open `colab/Train_PianoVision_T4.ipynb` directly in Google Colab. Choose **Runtime → Change runtime type → T4 GPU** and run the cells from top to bottom. The notebook needs no repository ZIP or separate training code. It stores prepared data under `MyDrive/PianoVision/data` and models, `metrics.json`, and loss curves under `MyDrive/PianoVision/models`.
2. For Android, either install the debug APK from that repository's [Releases](https://github.com/NightsProject/pianio-vision/releases) or open `android/` with Android Studio, JDK 17, and Android SDK 35, then build the `app` module. The minimum app version is Android 8.
3. Import `keynet_3.onnx` in **Models** and optionally import `keynet_3.json` in **Settings** for its thresholds. Models can be selected, renamed, replaced, and deleted. No trained model is bundled with the APK.
4. Frame the whole keyboard in a fixed landscape overhead view; calibrate its four corners if needed. Use **Live camera** or **Choose silent video → Transcribe video**. Review the piano roll and export JSON or MusicXML after recording/transcription.

The private repository's CI validates notebook syntax and builds an Android debug APK on pushes. The notebook's sanity checks and dataset evaluation run in Colab. A debug APK is intended for testing, not store distribution.

## References

1. [PianoVAM dataset and license](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1).
2. [V2N: piano video transcription repository](https://github.com/yonghyunk1m/V2N).
3. [CSC173 final-project instructions and templates](https://github.com/jjmmontemayor/csc173-1s-2026/tree/main/final-project).
