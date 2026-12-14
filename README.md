# Human Pose Estimation

Detects body joints, draws the skeleton and measures joint angles from a
webcam, video or image, using MediaPipe Pose Landmarker.

## Setup
1. `pip install mediapipe opencv-python numpy`
2. Download the model and keep it beside `pose_app.py`:
   https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full/resolve/main/pose_landmarker_full.task

## Run
    python pose_app.py                        # webcam
    python pose_app.py --source walk.mp4      # video
    python pose_app.py --source person.jpg    # image (saves result.jpg)

Video and webcam runs save the angles to `joint_angles.csv`.

## How it works
1. MediaPipe finds 33 body landmarks in each frame.
2. Lines join shoulders, elbows, wrists, hips, knees and ankles.
3. Vector math gives the angle at elbows, shoulders, hips and knees.
4. Angles are smoothed across frames to reduce shaking.

## Limitations
- Tracks one person at a time.
- Angles are measured in 2D, so they depend on the camera view.
- Hidden or poorly lit joints may be missed.