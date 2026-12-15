# Offline visual replay

This utility renders a PianoVAM MP4 with the exported three-frame hand-guided
ONNX model and the MediaPipe CPU hand-landmarker task. OpenCV DNN performs local
inference. It does not use ONNX Runtime or send telemetry. The visual overlay
is recreated in Python and is clearly labeled **not an APK screen capture**.
Its sample FPS is the video's sampling rate, not the Android detector's speed.

Provide the source MP4, model, matching JSON, hand task, and the keyboard
corners in source-video pixels (LT, RT, RB, LB). When available use PianoVAM's
`metadata.json` corner values; otherwise document approximate visual corners.
Run from the repository root:

```bash
uv run --project demo python demo/replay.py \
  --video path/to/recording.mp4 \
  --onnx path/to/keynet_hands_3.onnx \
  --settings path/to/keynet_hands_3.json \
  --task path/to/hand_landmarker.task \
  --corners LT_X LT_Y RT_X RT_Y RB_X RB_Y LB_X LB_Y \
  --start 10 --seconds 16 --fps 30 --hand-width 480 \
  --output demo-replay.mp4
```

The hand task can be extracted from a release APK with
`unzip -p app-release.apk assets/hand_landmarker.task > hand_landmarker.task`.
The script produces an MP4 without audio plus a JSON file with detected note
events. For a true Android app recording, follow the
[Android guide](../android/ANDROID_GUIDE.md#8-how-to-capture-an-honest-app-demo).
For broad browser playback, convert the generated MP4 with FFmpeg:

```bash
ffmpeg -i demo-replay.mp4 -c:v libx264 -pix_fmt yuv420p -movflags +faststart -an demo-replay-h264.mp4
```

For the example clip `2024-02-15_21-57-38.mp4` (1920 × 1080), the 16-second
replay used source seconds 10–26, 30 sampled FPS, the uploaded
`keynet_hands_3.onnx` and matching JSON (on/off 0.90/0.72), and **approximate
visual** corner coordinates `120 350 1840 345 1842 562 120 565`. It produced
69 completed events. These corner values were inferred from the video frame,
not checked against PianoVAM's metadata; the replay is a demonstration, not
an accuracy result. The source contains audio, but the replay omits it.
