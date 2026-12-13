"""All the settings of the game (camera, tracking, gesture thresholds, game)."""

from pathlib import Path

# Base project paths
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR / "models"

# ==============================================================================
# Webcam Settings
# ==============================================================================
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# Flip horizontally so movements match a mirror (natural for gesture control)
MIRROR_CAMERA = True

# Consider the camera temporarily unavailable if no valid frame arrives in this time
CAMERA_FRAME_TIMEOUT_SEC = 2.0

# ==============================================================================
# Hand Tracking Settings
# ==============================================================================
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MAX_NUM_HANDS = 2
MIN_HAND_DETECTION_CONFIDENCE = 0.6
MIN_HAND_PRESENCE_CONFIDENCE = 0.6
MIN_HAND_TRACKING_CONFIDENCE = 0.5

# ==============================================================================
# Pose Tracking Settings
# ==============================================================================
POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker_lite.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MIN_POSE_DETECTION_CONFIDENCE = 0.5
MIN_POSE_PRESENCE_CONFIDENCE = 0.5
MIN_POSE_TRACKING_CONFIDENCE = 0.5
MIN_POSE_LANDMARK_VISIBILITY = 0.5
BODY_LEAN_THRESHOLD = 0.14

# ==============================================================================
# Gesture Recognition Settings
# ==============================================================================
# Exponential moving average smoothing factors (0 < alpha <= 1; lower = smoother)
LEAN_SMOOTHING_ALPHA = 0.30
POSE_SMOOTHING_ALPHA = 0.35

# Geometric thresholds (normalized by hand palm scale or shoulder width)
PINCH_DISTANCE_RATIO = 0.34
OPEN_PALM_FINGER_RATIO = 1.18
OPEN_PALM_THUMB_RATIO = 0.45

# Arm elevation & T-Pose thresholds (normalized by shoulder width)
ARM_RAISED_RATIO = 0.18       # Wrist above shoulder by >= 0.18 * shoulder_width
TPOSE_ELBOW_EXT_RATIO = 0.32  # Elbow outside shoulder by >= 0.32 * shoulder_width
TPOSE_MAX_VERT_RATIO = 0.38   # Wrist/elbow vertically close to shoulder height

# Leg dance move thresholds (normalized by shoulder width)
KNEE_UP_MAX_DY_RATIO = 0.65   # Raised knee vertical gap to hip <= 0.65 * shoulder_width
KNEE_DOWN_MIN_DY_RATIO = 1.05 # Standing knee vertical gap to hip >= 1.05 * shoulder_width
WIDE_STANCE_RATIO = 1.45      # Standing ankle spread >= 1.45 * shoulder_width

# Turn-around (spin) move thresholds (Level 4)
# The back faces the camera when the face landmarks fade while the shoulders stay
# tracked, or when the left/right shoulders swap sides in the image.
SPIN_FACE_HIDDEN_VISIBILITY = 0.35   # Face fully hidden at or below this visibility
SPIN_FACE_SEEN_VISIBILITY = 0.75     # Face clearly seen at or above this visibility
SPIN_MIN_SHOULDER_VISIBILITY = 0.30  # Shoulders must still be tracked
SPIN_BACK_CONFIRM = 0.60             # Smoothed back score that counts as "back turned"
SPIN_RETURN_WINDOW_SEC = 3.0         # Time allowed to face the camera again
SPIN_SMOOTHING_ALPHA = 0.35

# Auto-advance when target dance pose stays >= 85%
POSE_MATCH_PASS_PERCENT = 85.0
POSE_MATCH_HOLD_FRAMES = 6

# Consecutive frames required before confirming discrete gestures
CONFIRM_FRAMES_OPEN_PALM = 6
CONFIRM_FRAMES_DOUBLE_PALM = 4
CONFIRM_FRAMES_PINCH = 3

# Action cooldowns (seconds) to avoid repeated accidental triggers
COOLDOWN_OPEN_PALM_SEC = 1.5
COOLDOWN_PINCH_SEC = 0.5

# ==============================================================================
# Pygame Game Settings
# ==============================================================================
GAME_TITLE = "RoboDance Match"
WINDOW_WIDTH = 1120
WINDOW_HEIGHT = 700
GAME_FPS = 60

STARTING_LIVES = 5
GOOD_MATCH_PERCENT = 65.0

# Neon Arcade Color Palette
BG_DARK = (14, 16, 32)
BG_PANEL = (24, 28, 52)
NEON_CYAN = (0, 235, 255)
NEON_PINK = (255, 70, 175)
NEON_GREEN = (45, 245, 145)
NEON_YELLOW = (255, 215, 65)
NEON_ORANGE = (255, 135, 55)
NEON_RED = (255, 75, 95)
TEXT_WHITE = (242, 246, 255)
TEXT_MUTED = (165, 178, 210)




