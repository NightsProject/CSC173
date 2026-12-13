#!/usr/bin/env python3
"""Download and prepare PianoVAM recordings for the standalone Colab notebook.

Source files persist in --source-dir. Only the selected cache and its manifest
need to be uploaded to MyDrive/PianoVision/data.
"""

import argparse
import csv
import json
import os
import random
import sys
import tempfile
import time
from collections import Counter
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
import requests
from huggingface_hub import hf_hub_url


REPO = "PianoVAM/PianoVAM_v1"
REVISION = "main"
MODEL_WIDTH, MODEL_HEIGHT = 624, 80
REPRESENTATION = "full_keyboard_624x80_roi3x3_30fps_v2"
REQUIRED = ("frames.npy", "labels.npy", "times.npy", "groups.npy")
SPLITS = ("train", "valid", "test")


def download_file(relative_path: str, source_dir: Path, session: requests.Session) -> Path:
    """Reuse an existing source file; commit a completed download atomically."""
    destination = source_dir / relative_path
    if destination.is_file() and destination.stat().st_size:
        print(f"Source exists, skipping download: {destination}", flush=True)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    url = hf_hub_url(REPO, relative_path, repo_type="dataset", revision=REVISION)
    print(f"Downloading {relative_path}", flush=True)
    try:
        with session.get(url, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            with temporary.open("wb") as stream:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        stream.write(chunk)
        if not temporary.stat().st_size:
            raise RuntimeError(f"Empty download: {relative_path}")
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def source_inventory(rows: list[dict]) -> dict[str, int]:
    counts = Counter(row["split"] for row in rows)
    return {
        "train": counts["train"] + counts["ext-train"],
        "valid": counts["valid"],
        "test": counts["test"],
    }


def select_rows(rows: list[dict], limits: dict[str, int | None], seed: int) -> list[dict]:
    pools = {split: [] for split in SPLITS}
    for row in rows:
        original = row["split"]
        if original not in ("train", "ext-train", "valid", "test"):
            continue  # Exclude blurry, four-hands, and other special recordings.
        record = dict(row)
        record["split"] = "train" if original == "ext-train" else original
        record["source_split"] = original
        pools[record["split"]].append(record)
    selected = []
    for offset, split in enumerate(SPLITS):
        pool = sorted(pools[split], key=lambda row: row["record_time"])
        limit = limits[split]
        if limit is not None:
            if limit < 1 or limit > len(pool):
                raise ValueError(f"--{split} must be 1..{len(pool)} or omitted for all")
            random.Random(seed + offset).shuffle(pool)
            pool = pool[:limit]
        if not pool:
            raise ValueError(f"No standard {split} recordings available")
        selected.extend(pool)
    selected.sort(key=lambda row: row["record_time"])
    if len({row["record_time"] for row in selected}) != len(selected):
        raise ValueError("Duplicate recording IDs")
    return selected


def parse_corners(row: dict) -> np.ndarray:
    """Read LT, RT, RB, LB from metadata.json, not from the video."""
    return np.float32([
        [float(value.strip()) for value in row[f"Point_{corner}"].split(",")]
        for corner in ("LT", "RT", "RB", "LB")
    ])


def get_notes(tsv_path: Path) -> list[tuple[float, float, int]]:
    with tsv_path.open(newline="") as stream:
        lines = [line for line in stream if line.strip() and not line.startswith("#")]
    if not lines:
        raise ValueError(f"Empty note labels: {tsv_path}")
    columns = ["onset", "key_offset", "frame_offset", "note", "velocity"]
    has_header = lines[0].split("\t")[0].strip() == "onset"
    rows = csv.DictReader(lines, delimiter="\t",
                          fieldnames=None if has_header else columns)
    notes = [(float(row["onset"]), float(row["key_offset"]), int(row["note"]))
             for row in rows]
    if not notes or any(end < start or not 21 <= pitch <= 108
                        for start, end, pitch in notes):
        raise ValueError(f"Invalid note labels: {tsv_path}")
    return notes


def sample_positions(count: int, fps: float, sample_fps: float,
                     max_seconds: float | None) -> list[tuple[int, float, int]]:
    duration = count / fps if max_seconds is None else min(count / fps, max_seconds)
    positions = []
    for timestamp in np.arange(0., duration, 1. / sample_fps):
        index = min(count - 1, round(timestamp * fps))
        if positions and index == positions[-1][0]:
            continue
        positions.append((index, index / fps, 0))
    if not positions:
        raise ValueError("No frames selected; check video duration and FPS")
    return positions


def frame_labels(positions: list[tuple[int, float, int]],
                 notes: list[tuple[float, float, int]]) -> tuple[np.ndarray, np.ndarray]:
    timestamps = np.array([position[1] for position in positions], dtype=np.float64)
    labels = np.zeros((len(positions), 88), np.uint8)
    for onset, offset, pitch in notes:
        start = np.searchsorted(timestamps, onset, side="left")
        end = np.searchsorted(timestamps, offset, side="left")
        labels[start:end, pitch - 21] = 1
    return labels, timestamps.astype(np.float32)


def selected_frames(capture, positions, stem):
    for group, members in groupby(enumerate(positions), key=lambda item: item[1][2]):
        selected = list(members)
        first_index = selected[0][1][0]
        capture.set(cv2.CAP_PROP_POS_FRAMES, first_index)
        next_index = first_index
        for output_index, (frame_index, timestamp, _) in selected:
            while next_index < frame_index:
                if not capture.grab():
                    raise RuntimeError(f"Video skip failed at frame {next_index}: {stem}")
                next_index += 1
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Video decode failed at frame {frame_index}: {stem}")
            next_index = frame_index + 1
            yield output_index, timestamp, group, frame


def cache_files_valid(target: Path, count: int) -> bool:
    """Check array headers and file lengths without reading every cached frame."""
    expected = {
        "frames.npy": ((count, MODEL_HEIGHT, MODEL_WIDTH), np.uint8),
        "labels.npy": ((count, 88), np.uint8),
        "times.npy": ((count,), np.float32),
        "groups.npy": ((count,), np.uint8),
    }
    for name, (shape, dtype) in expected.items():
        file = target / name
        if not file.is_file():
            return False
        try:
            array = np.load(file, mmap_mode="r", allow_pickle=False)
            valid = array.shape == shape and array.dtype == dtype
            del array
        except (OSError, ValueError, EOFError):
            return False
        if not valid:
            return False
    return True


def prepare_one(row: dict, cache_dir: Path, source_dir: Path, fps: float,
                seconds: float | None, session: requests.Session) -> dict:
    stem, split = row["record_time"], row["split"]
    target = cache_dir / split / stem
    marker = target / "done.json"
    # Preserve the complete source triplet even when a prepared cache exists.
    tsv = download_file(f"TSV/{stem}.tsv", source_dir, session)
    video = download_file(f"Video/{stem}.mp4", source_dir, session)
    if marker.exists():
        try:
            previous = json.loads(marker.read_text())
        except (OSError, ValueError):
            previous = {}
        if (previous.get("representation") == REPRESENTATION
                and previous.get("sample_fps") == fps
                and previous.get("max_seconds") == seconds
                and cache_files_valid(target, previous.get("sampled_frames", -1))):
            print(f"Cache exists, skipping preparation: {split}/{stem}", flush=True)
            return previous
        print(f"Cache incomplete or settings changed; rebuilding: {split}/{stem}", flush=True)

    notes = get_notes(tsv)
    corners = parse_corners(row)
    started = time.perf_counter()
    capture = cv2.VideoCapture(str(video))
    try:
        native_fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or native_fps < 1 or frame_count < 1:
            raise RuntimeError(f"Cannot decode saved source video: {video}")
        duration = frame_count / native_fps
        positions = sample_positions(frame_count, native_fps, fps, seconds)
        labels, times = frame_labels(positions, notes)
        (cache_dir / split).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"{stem}.tmp.", dir=cache_dir / split) as tmp:
            stage = Path(tmp)
            frames = np.lib.format.open_memmap(
                stage / "frames.npy", mode="w+", dtype=np.uint8,
                shape=(len(positions), MODEL_HEIGHT, MODEL_WIDTH))
            matrix = cv2.getPerspectiveTransform(
                corners, np.float32([[0, 0], [MODEL_WIDTH - 1, 0],
                                     [MODEL_WIDTH - 1, MODEL_HEIGHT - 1],
                                     [0, MODEL_HEIGHT - 1]]))
            for index, _, _, frame in selected_frames(capture, positions, stem):
                frames[index] = cv2.warpPerspective(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), matrix,
                    (MODEL_WIDTH, MODEL_HEIGHT))
            frames.flush()
            del frames
            np.save(stage / "labels.npy", labels)
            np.save(stage / "times.npy", times)
            np.save(stage / "groups.npy",
                    np.array([position[2] for position in positions], np.uint8))
            represented = [str(pitch) for onset, _, pitch in notes
                           if 0 <= onset < times[-1]]
            info = {
                "stem": stem, "split": split, "representation": REPRESENTATION,
                "fps": native_fps, "sample_fps": fps,
                "source_width": frame.shape[1], "source_height": frame.shape[0],
                "full_recording": seconds is None or seconds >= duration,
                "max_seconds": seconds, "sampled_frames": len(positions),
                "duration": duration,
                "selected_duration_seconds": min(duration, seconds)
                if seconds is not None else duration,
                "note_counts": dict(Counter(represented)),
                "ground_truth": notes, "corners": corners.tolist(),
                "preparation_seconds": {"decode_and_crop": round(time.perf_counter() - started, 2)},
            }
            (stage / "done.json").write_text(json.dumps(info))
            target.mkdir(parents=True, exist_ok=True)
            marker.unlink(missing_ok=True)
            for name in REQUIRED:
                os.replace(stage / name, target / name)
            os.replace(stage / "done.json", marker)  # Marker commits the cache last.
    finally:
        capture.release()
    print(f"Prepared {split}/{stem}: {len(positions)} frames at {fps:g} fps", flush=True)
    return info


def prepare_dataset(args: argparse.Namespace, session: requests.Session) -> list[dict]:
    metadata_path = download_file("metadata.json", args.source_dir, session)
    rows = list(json.loads(metadata_path.read_text()).values())
    available = source_inventory(rows)
    print(f"Available standard recordings: {available} (train includes ext-train)")
    if args.list_only:
        return []
    if getattr(args, "repair_existing", False):
        manifest = repair_existing_cache(args, rows, session)
        return prepare_selected_hands(args, manifest, session) if getattr(args, 'hands', False) else manifest
    mode = getattr(args, "mode", None) or prompt_preparation_mode()
    selected = select_rows(rows, {split: getattr(args, split) for split in SPLITS}, args.seed)
    summary = f"Selected: {dict(Counter(row['split'] for row in selected))}; mode={mode}"
    if mode == "cache":
        summary += (f"; fps={args.fps:g}; "
                    f"seconds={args.seconds if args.seconds is not None else 'full'}")
    print(summary, flush=True)
    if mode == "sources":
        for row in selected:
            stem = row["record_time"]
            download_file(f"TSV/{stem}.tsv", args.source_dir, session)
            download_file(f"Video/{stem}.mp4", args.source_dir, session)
            if getattr(args, 'hands', False):
                download_file(f"Handskeleton/{stem}.json", args.source_dir, session)
        print(f"Saved metadata.json and sources for {len(selected)} recordings in {args.source_dir}")
        print("No prepared cache was created; rerun and choose option 2 when ready.")
        return []
    manifest = []
    for row in selected:
        info = prepare_one(row, args.output, args.source_dir, args.fps, args.seconds, session)
        manifest.append({
            **{key: value for key, value in info.items() if key != "ground_truth"},
            "source_split": row["source_split"],
        })
    write_manifest(args.output, manifest)
    if getattr(args, 'hands', False):
        manifest = prepare_selected_hands(args, manifest, session)
    print(f"Ready: {len(manifest)} selected recordings in {args.output}")
    print(f"Saved reusable .mp4/.tsv/metadata.json sources in {args.source_dir}")
    return manifest


def prepare_selected_hands(args: argparse.Namespace, manifest: list[dict],
                           session: requests.Session) -> list[dict]:
    """Download selected MediaPipe tracks and add reusable fingertip arrays."""
    for row in manifest:
        download_file(f"Handskeleton/{row['stem']}.json", args.source_dir, session)
    # This module uses NumPy/OpenCV/ijson; no PyTorch training environment is needed.
    training_dir = str(Path(__file__).resolve().parents[1] / 'training')
    if training_dir not in sys.path:
        sys.path.insert(0, training_dir)
    from pianovision.prepare_hands import prepare_hand_cache
    prepare_hand_cache(args.output, args.source_dir)
    updated = []
    for row in manifest:
        marker = args.output / row['split'] / row['stem'] / 'done.json'
        info = json.loads(marker.read_text())
        updated.append({**{key: value for key, value in info.items()
                            if key != 'ground_truth'},
                        'source_split': row['source_split']})
    write_manifest(args.output, updated)
    return updated


def write_manifest(output: Path, manifest: list[dict]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2))
    os.replace(temporary, output / "manifest.json")


def repair_existing_cache(args: argparse.Namespace, rows: list[dict],
                          session: requests.Session) -> list[dict]:
    """Rebuild damaged entries selected in the current manifest, without reselection."""
    path = args.output / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"No {path}; run preparation with --mode cache first")
    previous = json.loads(path.read_text())
    if not isinstance(previous, list) or not previous:
        raise ValueError(f"Empty or invalid manifest: {path}")
    metadata = {row["record_time"]: row for row in rows}
    repaired = []
    for entry in previous:
        stem = entry["stem"]
        if stem not in metadata or entry["split"] not in SPLITS:
            raise ValueError(f"Unknown selected recording: {stem}")
        row = dict(metadata[stem])
        source_split = row["split"]
        row["split"] = "train" if source_split == "ext-train" else source_split
        if row["split"] != entry["split"] or source_split not in (
                "train", "ext-train", "valid", "test"):
            raise ValueError(f"Source split disagrees with {path}: {stem}")
        target = args.output / row["split"] / stem
        marker = target / "done.json"
        try:
            cached = json.loads(marker.read_text())
        except (OSError, ValueError):
            cached = {}
        if (cached.get("stem") == stem and cached.get("split") == row["split"]
                and cached.get("sampled_frames") == entry["sampled_frames"]
                and cached.get("representation") == REPRESENTATION
                and cached.get("sample_fps") == entry["sample_fps"]
                and cached.get("max_seconds") == entry.get("max_seconds")
                and cache_files_valid(target, entry["sampled_frames"])):
            info = cached
            print(f"Cache valid: {row['split']}/{stem}", flush=True)
        else:
            info = prepare_one(row, args.output, args.source_dir,
                               entry["sample_fps"], entry.get("max_seconds"), session)
        repaired.append({
            **{key: value for key, value in info.items() if key != "ground_truth"},
            "source_split": source_split,
        })
    write_manifest(args.output, repaired)
    print(f"Checked and repaired {len(repaired)} selected recordings in {args.output}")
    return repaired


def prompt_preparation_mode() -> str:
    print("1 = Download sources only (.mp4, .tsv, metadata.json; optional Handskeleton)")
    print("2 = Download sources and prepare the frame cache (optional fingertip hints)")
    try:
        response = input("Choose 1 or 2: ").strip()
    except EOFError as exc:
        raise ValueError("Interactive choice required; pass --mode sources or --mode cache") from exc
    if response not in ("1", "2"):
        raise ValueError("Choose exactly 1 or 2")
    return {"1": "sources", "2": "cache"}[response]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("PianoVision/data"),
                        help="Prepared cache folder to upload to MyDrive/PianoVision/data")
    parser.add_argument("--source-dir", type=Path, default=Path("PianoVision/source"),
                        help="Persistent metadata.json, TSV/*.tsv, and Video/*.mp4 folder")
    for split in SPLITS:
        parser.add_argument(f"--{split}", type=int, default=None,
                            help=f"Number of {split} recordings; omit for all")
    parser.add_argument("--fps", type=float, default=30.0, help="Prepared frame rate (default: 30)")
    parser.add_argument("--seconds", type=float, default=None,
                        help="Seconds from start of each recording; omit for full videos")
    parser.add_argument("--seed", type=int, default=42, help="Reproducible subset seed")
    parser.add_argument("--mode", choices=("sources", "cache"), default=None,
                        help="Skip the interactive source-only or cache-preparation prompt")
    parser.add_argument("--hands", action="store_true",
                        help="Include Handskeleton JSON; with --mode cache, prepare fingertip hints")
    parser.add_argument("--repair-existing", action="store_true",
                        help="Use current manifest to repair damaged .npy files without reselecting")
    parser.add_argument("--list-only", action="store_true",
                        help="Show available standard split counts without downloading videos")
    args = parser.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be a positive finite number")
    if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds < 1):
        parser.error("--seconds must be at least 1, or omitted for full recordings")
    if any(getattr(args, split) is not None and getattr(args, split) < 1 for split in SPLITS):
        parser.error("Recording counts must be positive or omitted")
    if args.output.resolve() == args.source_dir.resolve():
        parser.error("--output and --source-dir must be separate folders")
    if args.repair_existing and (args.list_only or args.mode == "sources"):
        parser.error("--repair-existing requires cache preparation, not source-only or list-only")
    with requests.Session() as session:
        prepare_dataset(args, session)


if __name__ == "__main__":
    main()
