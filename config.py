
# Source and model
SOURCE = "vidoes/video1.mp4"
MODEL = "yolo26n.pt"
DEVICE = "cpu"
CONF = 0.20
DEFAULT_FPS = 25

VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]

# Display
SHOW_WINDOW = True
SAVE_FULL_VIDEO = False

# Tracking history
SMOOTHING_FRAMES = 5
HISTORY_SECONDS = 15
MIN_TRACK_FRAMES = 10
TRACK_TIMEOUT_SECONDS = 2

# Movement thresholds (pixels per second)
MIN_MOVING_SPEED = 40
STOP_SPEED = 5
MAX_DECEL = 120

# Collision detection
COLLISION_IOU = 0.3
PRE_EVENT_WINDOW = 1.0
POST_EVENT_WINDOW = 1.5

# Sudden stop and abnormal movement
SUDDEN_STOP_WINDOW = 1.0
DIRECTION_CHANGE_DEG = 60
DIRECTION_WINDOW = 0.7

# Stalled vehicle
STALL_SECONDS = 10

# Event handling
EVENT_COOLDOWN_SECONDS = 10
CLIP_PRE_SECONDS = 5
CLIP_POST_SECONDS = 5

# Output folders
OUTPUT_DIR = "outputs"

# Lane regions
# Coordinates are examples only.
# Replace them with points from your actual video.
REGIONS = {
    "lane_1": [
        (339, 715), (487, 370), (615, 101), (719, 35),
        (731, 51), (793, 177), (894, 364), (1215, 599),
        (1277, 699), (339, 716)
    ],
    "lane_2": [
        (16, 714), (400, 279), (524, 133), (572, 76),
        (553, 67), (532, 64), (498, 73), (481, 77),
        (441, 84), (391, 110), (106, 264), (4, 314),
        (14, 715)
    ]
}