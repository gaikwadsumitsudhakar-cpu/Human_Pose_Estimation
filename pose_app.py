"""Human pose estimation with MediaPipe Pose Landmarker.

python pose_app.py                        # webcam
python pose_app.py --source walk.mp4      # video
python pose_app.py --source person.jpg    # image
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL = "pose_landmarker_full.task"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}
MIN_VISIBILITY = 0.5

# Pairs of landmark numbers joined to form the skeleton
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
         (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28)]
# Angle name -> (point A, joint, point C)
ANGLES = {
    "L elbow": (11, 13, 15), "R elbow": (12, 14, 16),
    "L shoulder": (13, 11, 23), "R shoulder": (14, 12, 24),
    "L hip": (11, 23, 25), "R hip": (12, 24, 26),
    "L knee": (23, 25, 27), "R knee": (24, 26, 28),
}


def angle(a, b, c):
    """Angle at point b, in degrees (0 to 180)."""
    ba, bc = np.subtract(a, b), np.subtract(c, b)
    length = np.linalg.norm(ba) * np.linalg.norm(bc)
    if length == 0:
        return None
    cos = np.clip(np.dot(ba, bc) / length, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def process(frame, landmarks, previous):
    """Draw the skeleton and return the joint angles."""
    h, w = frame.shape[:2]
    points = {}
    for i, lm in enumerate(landmarks):
        if i >= 11 and lm.visibility >= MIN_VISIBILITY:
            points[i] = (int(lm.x * w), int(lm.y * h))

    for a, b in BONES:
        if a in points and b in points:
            cv2.line(frame, points[a], points[b], (0, 255, 0), 3)
    for point in points.values():
        cv2.circle(frame, point, 5, (0, 0, 255), -1)

    angles = {}
    for name, (a, b, c) in ANGLES.items():
        if not (a in points and b in points and c in points):
            continue
        value = angle(points[a], points[b], points[c])
        if value is None:
            continue
        if name in previous:  # smooth to reduce shaking
            value = 0.6 * value + 0.4 * previous[name]
        angles[name] = value
        cv2.putText(frame, f"{value:.0f}", points[b],
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    for row, (name, value) in enumerate(angles.items()):
        cv2.putText(frame, f"{name}: {value:.0f} deg", (10, 25 + row * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return angles


def to_mp(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MediaPipe needs RGB
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def create_landmarker(mode):
    if not Path(MODEL).is_file():
        raise SystemExit(f"Model file missing: {MODEL} (see README.md)")
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=mode)
    return vision.PoseLandmarker.create_from_options(options)


def run_image(path):
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"Cannot read image: {path}")
    with create_landmarker(vision.RunningMode.IMAGE) as landmarker:
        result = landmarker.detect(to_mp(frame))
    if not result.pose_landmarks:
        print("No person found")
    else:
        for name, value in process(frame, result.pose_landmarks[0], {}).items():
            print(f"{name}: {value:.1f}")
    cv2.imwrite("result.jpg", frame)
    print("Saved result.jpg")


def run_video(source):
    is_camera = source.isdigit()
    video = cv2.VideoCapture(int(source) if is_camera else source)
    if not video.isOpened():
        raise SystemExit(f"Cannot open: {source}")
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    start, frame_no, last_ms, previous = time.monotonic(), 0, -1, {}

    with create_landmarker(vision.RunningMode.VIDEO) as landmarker, \
            open("joint_angles.csv", "w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["time_ms", *ANGLES])
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if is_camera:
                ms = int((time.monotonic() - start) * 1000)
            else:
                ms = int(frame_no * 1000 / fps)
            ms = max(ms, last_ms + 1)  # timestamps must keep increasing
            last_ms, frame_no = ms, frame_no + 1

            result = landmarker.detect_for_video(to_mp(frame), ms)
            if result.pose_landmarks:
                previous = process(frame, result.pose_landmarks[0], previous)
                writer.writerow([ms] + [round(previous[n], 1)
                                        if n in previous else ""
                                        for n in ANGLES])
            else:
                previous = {}

            cv2.imshow("Pose estimation - press q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    video.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0",
                        help="camera number, image file or video file")
    source = parser.parse_args().source
    if Path(source).suffix.lower() in IMAGE_TYPES:
        run_image(source)
    else:
        run_video(source)


if __name__ == "__main__":
    main()