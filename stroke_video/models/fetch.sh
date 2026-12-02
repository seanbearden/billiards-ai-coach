#!/bin/sh
# Fetches the two MediaPipe model files into this folder. "python run_all.py check" then compares them with the
# checksums of the files the published numbers were made with (paths.py).
cd "$(dirname "$0")" || exit 1
curl -L --fail -o pose.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
curl -L --fail -o face.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
ls -l pose.task face.task
