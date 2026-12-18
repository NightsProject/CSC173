# CSC173 Course Projects

**Bobeth Jr. B. Maghuyop · 2023-0246**  
Mindanao State University – Iligan Institute of Technology · First Semester, AY 2026–2027

This repository collects the CSC173 activities and two course projects. Each project has its own README with setup instructions, methodology, and results.

## Projects

| Project | Overview | Start here |
| --- | --- | --- |
| **Midterms — Essenza** | A FastAPI web app for extreme text summarization. It compares a baseline FLAN-T5-small model with a fine-tuned model at 10%, 20%, and 30% maximum summary lengths. | [Essenza README](<midterms project - essenza/README.md>) · [Quick start](<midterms project - essenza/QUICKSTART.md>) |
| **Final — Piano Vision** | An Android live-camera app that detects piano key presses from an overhead view of an 88-key keyboard and exports note events as JSON or MusicXML. The repository also contains the local training pipeline. | [Piano Vision README](final-project/README.md) · [Progress report](final-project/progress.md) |

The [Piano Vision presentation + demo](https://youtu.be/6Gi7OL9IWQs) shows the final project. Its [Android guide](final-project/docs/android.md) covers the app and APK build; the [training guide](final-project/docs/training-guide.md) covers dataset preparation and model export.

## Activities

Course activities are organized under [`activities/`](activities/): [03](activities/03/), [04](activities/04/), and [05](activities/05/).

## Getting started

Clone the repository, then open the README for the project you want to run:

```bash
git clone https://github.com/NightsProject/CSC173.git
cd CSC173
```

Essenza needs its model checkpoints for inference. Piano Vision needs a compatible exported ONNX model and matching settings JSON for live transcription; the dataset cache and trained weights are not included in this repository. Follow each project's README for the required files and commands.
