"""Shared fingertip-to-key geometry for cache preparation and ONNX input.

MediaPipe only supplies 2D fingertips. Proximity is evidence of *which* keys
could be pressed; the keyboard image still decides whether a key moved.
"""
import numpy as np

FINGERTIPS = (4, 8, 12, 16, 20)
HAND_FEATURES = 'fingertip_proximity_88_presence_v1'
KEYS = 88
HINT_SIZE = KEYS + 1
GATE_STRENGTH = 0.75


def key_boxes():
    """88 key anchors in the 1248 x 160 rectified keyboard coordinates."""
    black = {1, 3, 6, 8, 10}
    white_width = 1248 / 52
    boxes = []
    white_index = 0
    for midi in range(21, 109):
        if midi % 12 in black:
            x = white_index * white_width
            boxes.append((round(x - white_width * .35), 0,
                          round(x + white_width * .35), round(160 * .73)))
        else:
            x = white_index * white_width
            boxes.append((round(x), round(160 * .34), round(x + white_width), 160))
            white_index += 1
    assert white_index == 52 and len(boxes) == KEYS
    return boxes


def fingertip_prior(points, corners, image_width, image_height, boxes):
    """Return 88 per-key proximity scores plus a detected-hand flag.

    points: MediaPipe normalized fingertip (x,y) pairs on the *original* image.
    corners: LT, RT, RB, LB in original image pixels.
    boxes: 88 keyboard boxes on the 1248x160 coordinate system.
    """
    import cv2

    hint = np.zeros(HINT_SIZE, dtype=np.float32)
    if not points:
        return hint
    src = np.asarray(corners, np.float32)
    dst = np.float32([[0, 0], [623, 0], [623, 79], [0, 79]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    pixels = np.float32([[(x * image_width, y * image_height)] for x, y in points])
    mapped = cv2.perspectiveTransform(pixels, matrix).reshape(-1, 2)
    key_boxes = np.asarray(boxes, np.float32) / 2.0
    for x, y in mapped:
        if not (-16 <= x <= 640 and -16 <= y <= 96):
            continue
        dx = np.maximum(np.maximum(key_boxes[:, 0] - x, x - key_boxes[:, 2]), 0)
        dy = np.maximum(np.maximum(key_boxes[:, 1] - y, y - key_boxes[:, 3]), 0)
        hint[:KEYS] = np.maximum(hint[:KEYS],
                                 np.exp(-.5 * ((dx / 8.) ** 2 + (dy / 8.) ** 2)))
    hint[-1] = 1.0  # Hand was seen, even if its tips lie outside the keybed.
    return hint
