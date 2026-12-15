#!/usr/bin/env python3
"""Render a local visual replay using OpenCV DNN and MediaPipe on CPU."""

import argparse
import json
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

TIPS = (4, 8, 12, 16, 20)
EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
         (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
         (5, 9), (9, 13), (13, 17))
COLORS = {"left": (255, 218, 102), "right": (198, 144, 250),
          "unknown": (201, 184, 173)}


def key_boxes():
    black = {1, 3, 6, 8, 10}
    boxes = []
    whites = 0
    step = 1248 / 52
    for midi in range(21, 109):
        x = whites * step
        if midi % 12 in black:
            boxes.append((round(x - .35 * step), 0, round(x + .35 * step),
                          round(160 * .73)))
        else:
            boxes.append((round(x), round(160 * .34), round(x + step), 160))
            whites += 1
    assert whites == 52 and len(boxes) == 88
    return np.asarray(boxes, np.float32)


BOXES = key_boxes()


def hand_region(corners, width, height):
    left, top = corners.min(axis=0)
    right, bottom = corners.max(axis=0)
    key_width, key_height = right - left, bottom - top
    x_pad = max(key_width * .25, width * .08)
    y_pad = max(key_height, height * .08)
    x0 = int(np.clip(left - x_pad, 0, width - 1))
    x1 = int(np.clip(right + x_pad, x0 + 1, width))
    y0 = int(np.clip(top - y_pad, 0, height - 1))
    y1 = int(np.clip(bottom + max(3.5 * key_height, height * .2), y0 + 1, height))
    return x0, y0, x1, y1


def detect(detector, frame, corners, timestamp_ms, hand_width):
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = hand_region(corners, width, height)
    crop = frame[y0:y1, x0:x1]
    scale = min(1., hand_width / crop.shape[1], hand_width / crop.shape[0])
    if scale < 1:
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)),
                                 max(1, int(crop.shape[0] * scale))))
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    result = detector.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
    hands = []
    for index, landmarks in enumerate(result.hand_landmarks):
        points = np.asarray([(landmark.x * crop.shape[1] / scale + x0,
                              landmark.y * crop.shape[0] / scale + y0)
                             for landmark in landmarks], np.float32)
        categories = result.handedness[index] if index < len(result.handedness) else []
        best = max(categories, key=lambda c: c.score) if categories else None
        side = best.category_name.lower() if best and best.score >= .6 else "unknown"
        hands.append((side if side in COLORS else "unknown", points))
    return hands


def proximity(hands, corners):
    values = np.zeros(89, np.float32)
    if not hands:
        return values, {}
    transform = cv2.getPerspectiveTransform(
        corners, np.float32([[0, 0], [623, 0], [623, 79], [0, 79]]))
    scores = {side: np.zeros(88, np.float32) for side, _ in hands}
    boxes = BOXES / 2
    for side, points in hands:
        mapped = cv2.perspectiveTransform(points[list(TIPS), None], transform).reshape(-1, 2)
        for x, y in mapped:
            if not (-16 <= x <= 640 and -16 <= y <= 96):
                continue
            dx = np.maximum(np.maximum(boxes[:, 0] - x, x - boxes[:, 2]), 0)
            dy = np.maximum(np.maximum(boxes[:, 1] - y, y - boxes[:, 3]), 0)
            scores[side] = np.maximum(scores[side],
                np.exp(-.5 * ((dx / 8) ** 2 + (dy / 8) ** 2)))
    for score in scores.values():
        values[:88] = np.maximum(values[:88], score)
    values[88] = 1
    return values, scores


def side_for(scores, key):
    left = scores.get("left", np.zeros(88))[key]
    right = scores.get("right", np.zeros(88))[key]
    if max(left, right) < .35 or abs(left - right) < .08:
        return "unknown"
    return "left" if left > right else "right"


def panel(image, x0, y0, x1, y1, alpha):
    layer = image.copy()
    cv2.rectangle(layer, (x0, y0), (x1, y1), (20, 30, 45), -1)
    cv2.addWeighted(layer, alpha, image, 1 - alpha, 0, image)
    cv2.rectangle(image, (x0, y0), (x1, y1), (112, 144, 180), 1)


def render(frame, corners, active, hands, notes, timestamp, warmup):
    image = cv2.resize(frame, (1280, 720))
    sx, sy = 1280 / frame.shape[1], 720 / frame.shape[0]
    dest = corners * (sx, sy)
    warp = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [1247, 0], [1247, 159], [0, 159]]),
        dest.astype(np.float32))
    for key in np.flatnonzero(active):
        left, top, right, bottom = BOXES[key]
        polygon = cv2.perspectiveTransform(
            np.float32([[[left, top]], [[right, top]],
                        [[right, bottom]], [[left, bottom]]]), warp).reshape(-1, 2).astype(np.int32)
        layer = image.copy()
        cv2.fillPoly(layer, [polygon], (148, 226, 110))
        cv2.addWeighted(layer, .45, image, .55, 0, image)
        cv2.polylines(image, [polygon], True, (192, 255, 181), 2, cv2.LINE_AA)
    for side, landmarks in hands:
        pts = np.int32(landmarks * (sx, sy))
        color = COLORS[side]
        for a, b in EDGES:
            cv2.line(image, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
        for tip in TIPS:
            cv2.circle(image, tuple(pts[tip]), 5, color, -1, cv2.LINE_AA)
        cv2.putText(image, side.upper(), tuple(pts[0] + (10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)
    panel(image, 10, 10, 1270, 72, .83)
    cv2.putText(image, "PIANO VISION  |  OFFLINE MODEL REPLAY", (25, 38),
                cv2.FONT_HERSHEY_SIMPLEX, .74, (245, 248, 251), 2, cv2.LINE_AA)
    cv2.putText(image,
                f"source {timestamp:.1f}s  |  30 sampled FPS  |  "
                f"{len(hands)} hands  |  {int(active.sum())} active keys", (25, 61),
                cv2.FONT_HERSHEY_SIMPLEX, .46, (180, 226, 244), 1, cv2.LINE_AA)
    cv2.putText(image, "OFFLINE REPLAY - NOT APK SCREEN CAPTURE", (860, 38),
                cv2.FONT_HERSHEY_SIMPLEX, .46, (117, 213, 255), 1, cv2.LINE_AA)
    panel(image, 10, 554, 1270, 710, .72)
    cv2.putText(image, "NOTE TIMELINE  |  LEFT / RIGHT / UNKNOWN  |  LAST 20 SECONDS",
                (25, 579), cv2.FONT_HERSHEY_SIMPLEX, .51, (230, 235, 244), 1, cv2.LINE_AA)
    for side, y in (("left", 610), ("right", 652), ("unknown", 693)):
        cv2.putText(image, side.upper(), (25, y), cv2.FONT_HERSHEY_SIMPLEX, .49,
                    COLORS[side], 1, cv2.LINE_AA)
        cv2.line(image, (140, y + 6), (1252, y + 6), (78, 93, 115), 1)
        for event in notes:
            if event["hand"] != side or event["end"] < timestamp - 20:
                continue
            left = max(event["start"], timestamp - 20)
            right = min(event["end"], timestamp)
            x0 = int(143 + (left - timestamp + 20) / 20 * 1106)
            x1 = max(x0 + 2, int(143 + (right - timestamp + 20) / 20 * 1106))
            cv2.rectangle(image, (x0, y - 14), (x1, y + 4), COLORS[side], -1)
    if warmup:
        cv2.putText(image, "Warming up 3-frame input", (25, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (117, 213, 255), 2, cv2.LINE_AA)
    return image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "onnx", "settings", "task", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--corners", type=float, nargs=8, required=True)
    p.add_argument("--start", type=float, default=10)
    p.add_argument("--seconds", type=float, default=16)
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--hand-width", type=int, default=480)
    args = p.parse_args()
    config = json.loads(args.settings.read_text())
    assert (config["window"], config["height"], config["width"]) == (3, 80, 624)
    assert config["hand_features"] == "fingertip_proximity_88_presence_v1"
    corners = np.float32(args.corners).reshape(4, 2)
    transform = cv2.getPerspectiveTransform(
        corners, np.float32([[0, 0], [623, 0], [623, 79], [0, 79]]))
    model = cv2.dnn.readNetFromONNX(str(args.onnx))
    assert model.getUnconnectedOutLayersNames() == ("logits",)
    cap = cv2.VideoCapture(str(args.video))
    assert cap.isOpened(), f"Cannot open {args.video}"
    native_fps = cap.get(cv2.CAP_PROP_FPS)
    assert native_fps >= args.fps > 0
    first = round(args.start * native_fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    frame_index = first
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.task)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2,
        min_hand_presence_confidence=.35, min_tracking_confidence=.35)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output),
                             cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (1280, 720))
    assert writer.isOpened()
    frames = deque(maxlen=3)
    active = np.zeros(88, bool)
    started = np.zeros(88)
    hands_by_key = ["unknown"] * 88
    notes = []
    last_hands = []
    last_seen = -10
    completed = 0
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        while completed < round(args.seconds * args.fps):
            wanted = round((args.start + completed / args.fps) * native_fps)
            while frame_index < wanted:
                if not cap.grab():
                    break
                frame_index += 1
            ok, image = cap.read()
            if not ok:
                break
            frame_index += 1
            t = (frame_index - 1) / native_fps
            observed = detect(detector, image, corners, max(1, round(t * 1000)),
                              args.hand_width)
            if observed:
                last_hands, last_seen = observed, t
            gate_hands = last_hands if t - last_seen <= .35 else []
            shown_hands = last_hands if t - last_seen <= .65 else []
            hints, scores = proximity(gate_hands, corners)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            rectified = cv2.warpPerspective(gray, transform, (624, 80))
            frames.append(rectified.astype(np.float32) / 255)
            if len(frames) == 3:
                model.setInput(np.stack(frames)[None], "frames")
                model.setInput(hints[None], "fingertips")
                logits = model.forward("logits")[0]
                probabilities = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
                probabilities = np.where(
                    (hints[88] >= .5) & (hints[:88] >= .5), probabilities, 0)
                for key, probability in enumerate(probabilities):
                    if not active[key] and probability >= config["threshold_on"]:
                        active[key] = True
                        started[key] = t
                        hands_by_key[key] = side_for(scores, key)
                    elif active[key] and probability < config["threshold_off"]:
                        if t - started[key] >= .03:
                            notes.append({"midi": key + 21, "start": float(started[key]),
                                          "end": float(t), "hand": hands_by_key[key]})
                        active[key] = False
                        hands_by_key[key] = "unknown"
                    elif active[key] and hands_by_key[key] == "unknown":
                        hands_by_key[key] = side_for(scores, key)
            open_notes = [
                {"midi": key + 21, "start": float(started[key]),
                 "end": float(t), "hand": hands_by_key[key]}
                for key in np.flatnonzero(active)]
            writer.write(render(image, corners, active, shown_hands,
                                notes + open_notes, t, len(frames) < 3))
            completed += 1
            if completed % 90 == 0:
                print(f"{completed} frames; {len(notes)} completed notes", flush=True)
    writer.release()
    cap.release()
    args.output.with_suffix(".json").write_text(json.dumps({
        "source_video": args.video.name, "start_seconds": args.start,
        "duration_seconds": completed / args.fps, "sample_fps": args.fps,
        "model": args.onnx.name, "settings": config, "hand_width": args.hand_width,
        "inference_backend": "OpenCV DNN CPU",
        "replay": "Offline model replay; not APK screen capture or device FPS",
        "corners": corners.tolist(), "notes": notes}, indent=2))
    print(f"Wrote {args.output}; {completed} frames, {len(notes)} notes")


if __name__ == "__main__":
    main()
