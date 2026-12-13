# RoboDance Match: webcam dance game with MediaPipe

A robot dances, you copy its moves in front of your webcam.
**MediaPipe** tracks your hands (21 points) and body (33 points), a rule-based recognizer scores each move from 0 to 100 %,
and the game itself runs in **Pygame** at 60 FPS.

| Home screen | Gameplay |
|---|---|
| ![Home screen](docs/home.png) | ![Gameplay](docs/gameplay.png) |

*Screenshots from the keyboard preview mode. In the real game, the right panel shows the webcam feed with the tracked skeleton.*

## How it works

```mermaid
flowchart LR
    CAM[Webcam<br/>OpenCV, own thread] --> MP[MediaPipe<br/>Hands + Pose]
    MP --> GR[GestureRecognizer<br/>geometric rules, smoothing]
    GR -->|score 0-100 %| GAME[Pygame game loop<br/>60 FPS]
    GAME --> ROBOT[Animated robot,<br/>score, combo, levels]
```

- **Vision thread:** the webcam and MediaPipe run in a background thread so the game never waits for the camera (`main.py`, `camera.py`).
- **Move recognition** (`gesture_recognition.py`): every move is scored with geometric rules on the landmarks
  (angles, distances, positions), normalized by shoulder width or palm size so it works at any distance from the camera.
  Scores are smoothed and must be held briefly to count, which removes jitter.
- **12 moves:** arms up, T-pose, lean left/right, one hand up, knee up, wide stance, double palm, pinch snap and a full turn-around
  (detected when the body's back faces the camera, then the front again).
- **4 levels** with faster music and stricter thresholds: upper body, hand gestures, legs, then turn-around (`levels.py`).
- **Procedural audio:** music and sound effects are generated with NumPy, no audio files (`audio.py`).
- **Hands-free menus:** show an open palm to start or replay.

Recognition uses MediaPipe's pre-trained models plus hand-written rules; no model was trained for this project.

## Run it

Python 3.10+ and a free webcam (close Teams, Zoom, etc.).

```
pip install -r requirements.txt
python main.py
```

On Windows you can also double-click `run.bat`, which creates a virtual environment and installs everything.
The MediaPipe models (`hand_landmarker.task`, `pose_landmarker_lite.task`) are downloaded automatically into `models/` on first launch.

**Controls:** open palm = start, copy the robot's pose (85 % or more) to validate, `S` = mute, `Esc` = quit.
For levels 3 and 4, step back so your legs are visible.

## Tests

Each part can be tested on its own:

```
python tests/test_camera.py              # webcam
python tests/test_hand_tracking.py       # MediaPipe Hands
python tests/test_pose_tracking.py       # MediaPipe Pose
python tests/test_gesture_recognition.py # live move scores
python tests/test_pygame_game.py         # game with the keyboard, no webcam
```

## Context

Mini-project for the Gesture Interaction course, VR & Game Engineering, EPI Digital School (Sousse, Tunisia), December 2026.

## Credits

Hand and pose models: [MediaPipe](https://github.com/google-ai-edge/mediapipe) by Google, Apache-2.0 licence (downloaded at runtime, not stored in this repository).

**Author:** Rawane Ben Ismail - [LinkedIn](https://www.linkedin.com/in/rawane-ben-ismail/)
