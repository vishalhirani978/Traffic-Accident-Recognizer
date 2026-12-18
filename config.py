# Traffic Accident Recognizer — Configuration
# All tunable parameters live in this file.
#
# IMPORTANT NOTE ON TUNING:
# Speed, deceleration, and distance thresholds below are measured in pixels
# (pixels/sec and pixels/sec^2). Because pixel distances depend on video
# resolution, camera height, and viewing angle, you MUST re-tune these
# values for each new camera or video source.

# --- Source and model ---
# Video file path, webcam index (e.g. 0), or RTSP/HTTP stream URL
SOURCE = "vidoes/rearend (3).mp4"
MODEL = "yolo26n.pt"
# "auto" selects GPU ("0") if CUDA is available, otherwise "cpu"
DEVICE = "auto"
# Inference image size (640 targets >=10 FPS on CPU with yolo26n.pt)
IMGSZ = 640
# Tracker config: "bytetrack.yaml" (fast, handles low-contrast CCTV) or "botsort.yaml"
TRACKER = "bytetrack.yaml"
CONF = 0.25
DEFAULT_FPS = 25

# COCO vehicle classes to track (verified against loaded model at startup)
VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]

# Live stream reconnection settings
RECONNECT_ATTEMPTS = 5
RECONNECT_DELAY = 2.0

# --- Display and recording ---
SHOW_WINDOW = True
SAVE_FULL_VIDEO = False

# --- Tracking history ---
SMOOTHING_FRAMES = 5
# Must be at least STALL_SECONDS so stalled-vehicle detection has full history
HISTORY_SECONDS = 15
MIN_TRACK_FRAMES = 10
TRACK_TIMEOUT_SECONDS = 2

# --- Movement thresholds (pixels per second / second^2) ---
MIN_MOVING_SPEED = 40
STOP_SPEED = 20
MAX_DECEL = 85

# --- Collision detection ---
# Strong collision: boxes overlap this much AND both vehicles stop afterwards.
COLLISION_IOU = 0.3
PRE_EVENT_WINDOW = 1.0
POST_EVENT_WINDOW = 1.5

# --- Rear-end collision refinement ---
# In a rear-end impact the two boxes often do NOT reach COLLISION_IOU (the lead
# vehicle is partly occluded) and the vehicles may be pushed forward instead of
# stopping. The values below add geometric + motion signals so genuine rear-end
# collisions are still caught without treating every overlap as an accident.
# A pair is a rear-end candidate only while it is (a) longitudinally close,
# (b) laterally aligned to the same lane, and (c) closing at a meaningful rate.
# Lateral offset allowed, as a fraction of the average box size of the pair.
REAR_END_LATERAL_FACTOR = 0.20
# Longitudinal gap allowed at contact, as a fraction of the average box size.
REAR_END_GAP_FACTOR = 0.9
# The lead vehicle must be slower than this (px/s) to be a rear-end target.
# A following vehicle passing faster traffic does not qualify.
REAR_END_LEADER_MAX_SPEED = 40
# Both vehicles need this much tracked history (seconds) before a rear-end
# candidate is considered, so early-frame speed noise cannot trigger events.
REAR_END_MIN_HISTORY_SECONDS = 0.8
# Minimum closing speed (follower faster than leader) in px/s.
REAR_END_MIN_CLOSING = 60
# The follower must itself be moving forward at least this fast (px/s) along
# the lane; this rejects pairs of slow/jittering vehicles that only appear to
# close because of detection noise.
REAR_END_MIN_FOLLOWER_SPEED = 70
# Minimum sharp deceleration (px/s^2) by the follower or the leader at contact.
REAR_END_MIN_DECEL = 55
# Contact geometry must persist this many frames before an event can fire.
REAR_END_MIN_CONTACT_FRAMES = 3
# A vehicle at/below this speed is considered "slowed after impact" (px/s).
REAR_END_SLOW_SPEED = 25

# --- Sudden stop and abnormal movement ---
SUDDEN_STOP_WINDOW = 1.0
DIRECTION_CHANGE_DEG = 60
DIRECTION_WINDOW = 0.7

# --- Stalled vehicle ---
STALL_SECONDS = 10

# --- Event handling and outputs ---
EVENT_COOLDOWN_SECONDS = 10
ALERT_DISPLAY_SECONDS = 3.0
CLIP_PRE_SECONDS = 5
CLIP_POST_SECONDS = 5
# --- Output folders ---
OUTPUT_DIR = "outputs"

# --- Phase 2: Confirmation Model (optional) ---
# Set ENABLE_CONFIRMATION_MODEL = True after fine-tuning a YOLO accident model
# with train_accident_model.py and setting CONFIRMATION_MODEL_PATH.
ENABLE_CONFIRMATION_MODEL = False
CONFIRMATION_MODEL_PATH = "models/accident_best.pt"
CONFIRM_CONF = 0.35
CONFIRM_IMGSZ = 640
# Class names (or substrings) in the confirmation model that indicate an accident
CONFIRM_CLASSES = ["accident", "crash", "collision"]
# Minimum frames around the rule event that must match CONFIRM_CLASSES to confirm
CONFIRM_MIN_HITS = 2
# Sample every Nth frame from the event clip window for fast CPU confirmation
CONFIRM_FRAME_STRIDE = 3
# If True, only confirmed events are saved/alerted; if False, all rule events are kept
REQUIRE_MODEL_CONFIRMATION = False

# --- Phase 2: Telegram Alerts (optional) ---
# Bot token and chat ID MUST be set in environment variables (never hardcoded here).
ENABLE_TELEGRAM_ALERTS = False
TELEGRAM_TOKEN_ENV = "TELEGRAM_BOT_TOKEN"
TELEGRAM_CHAT_ID_ENV = "TELEGRAM_CHAT_ID"
# If True, send Telegram alerts only for events confirmed by the Phase 2 model
ALERT_ONLY_CONFIRMED = False

# --- Lane regions ---
# Dictionary mapping region names to polygon point lists [(x, y), ...].
# Run `python define_regions.py` to click and generate coordinates for your video.
REGIONS = {
    "lane_1": [(46, 171), (241, 94), (328, 41), (353, 7), (361, 5), (1275, 3), (1276, 428), (1182, 523), (1050, 628), (930, 703), (49, 703), 
(48, 171)],
}