"""Run the BIM-Bot person-analysis paths on reproducible, prerecorded inputs."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import ASSETS


def file_hash(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def neutral_status(*_args, **_kwargs):
    # This demonstration verifies person boxes and pose association only.
    return {"pose": "unknown", "injury": "Unknown", "trapped": "Unknown"}


def unavailable_pose(*_args, **_kwargs):
    raise RuntimeError("Intentional pose failure for the integration check")


def save_overlay(cv, target, overlay):
    if not cv.imwrite(str(target), overlay):
        raise OSError(f"Could not save {target}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sar-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    repo = options.sar_repo.resolve()
    destination = options.output.resolve()
    detector_path, pose_path = repo / "best.pt", repo / "yolo11s-pose.pt"
    image_path = Path(ASSETS) / "bus.jpg"
    for path in (detector_path, pose_path, image_path, repo / "features/person_analysis.py"):
        if not path.is_file():
            parser.error(f"Missing required local file: {path}")

    sys.path.insert(0, str(repo))
    from features.live_camera import LiveCamera
    from features.nightvision import NightVision
    from features.person_analysis import PersonAnalysis, draw_people

    destination.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    detector = YOLO(str(detector_path))
    if detector.names.get(14, "").lower() != "person":
        raise ValueError("The deployed detector should have person at class index 14.")
    pose_model = YOLO(str(pose_path))

    def detect(frame, **settings):
        return detector.predict(frame, device="cpu", verbose=False, **settings)

    def pose(frame, **settings):
        return pose_model.predict(frame, device="cpu", verbose=False, **settings)

    picture = cv2.imread(str(image_path))
    if picture is None:
        raise ValueError("The packaged Ultralytics example image is unreadable.")
    background = np.full((480, 640, 3), 96, dtype=np.uint8)
    main_state = LiveCamera(None, None, cv2, np)
    main_analysis = PersonAnalysis(cv2, neutral_status, "main")
    night = NightVision(None, None, cv2, np, lambda: detect,
                        pose_factory=lambda: pose, classifier=neutral_status)
    results = []

    cases = [
        ("main_person", "main", picture,
         lambda frame: main_analysis.analyze(frame, main_state, detect, pose), True, None),
        ("night_person", "nightvision", picture, night.analyze, True, None),
        ("main_background", "main", background,
         lambda frame: main_analysis.analyze(frame, main_state, detect, pose), False, None),
        ("main_pose_unavailable", "main", picture,
         lambda frame: main_analysis.analyze(frame, main_state, detect, unavailable_pose),
         True, False),
    ]
    for case, source, frame, analyze, expected_boxes, expected_pose_match in cases:
        detections = analyze(frame)
        passed = bool(detections) == expected_boxes and all(d["source"] == source for d in detections)
        if expected_pose_match is False:
            passed = passed and all(not d["pose_matched"] for d in detections)
        image_file = f"{case}.jpg"
        overlay = draw_people(cv2, frame.copy(), detections, 0.0)
        save_overlay(cv2, destination / image_file, overlay)
        results.append({
            "case": case, "source": source, "passed": passed,
            "boxes_returned": len(detections),
            "pose_matches": sum(d["pose_matched"] for d in detections),
            "overlay": image_file,
            "detections": [{"xyxy": d["box"], "confidence": d["confidence"],
                            "pose_matched": d["pose_matched"]} for d in detections],
        })
        print(f"{case}: {'PASS' if passed else 'FAIL'} | {len(detections)} person boxes")

    record = {
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Offline integration demonstration with official and generated sample images",
        "device": "CPU",
        "versions": {name: version(name) for name in ("ultralytics", "torch", "numpy")},
        "detector": {"file": detector_path.name, "sha256": file_hash(detector_path),
                     "person_class": 14, "confidence": 0.25},
        "pose": {"file": pose_path.name, "sha256": file_hash(pose_path)},
        "code_hashes": {name: file_hash(repo / "features" / name)
                        for name in ("live_camera.py", "person_analysis.py", "nightvision.py")},
        "sample": {"file": image_path.name, "sha256": file_hash(image_path),
                   "credit": "Ultralytics documentation sample, https://ultralytics.com/images/bus.jpg"},
        "results": results,
    }
    (destination / "integration_run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if not all(case["passed"] for case in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
