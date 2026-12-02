MediaPipe model files used by the analysis. They are Google's published models, unchanged, saved here under short names.

pose.task   pose landmarks (body), the "heavy" model, float16
            from   https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
            size   30,664,242 bytes
            sha256 64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b
            used by pose.py, pose_img.py, pose_sparse.py, figlib.py

face.task   face landmarks with blendshapes, float16, version 1
            from   https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
            size   3,758,596 bytes
            sha256 64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff
            used by face_pass.py

The pose URL ends in "latest", so a later download may be a newer file. The checksum above says which file the published
numbers were made with; "python run_all.py check" compares the files in this folder against these checksums.

To fetch them again: sh fetch.sh (in this folder), which runs
  curl -L -o pose.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
  curl -L -o face.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
