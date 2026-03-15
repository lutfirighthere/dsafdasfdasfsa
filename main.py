import time
import math
from collections import deque
import cv2
import mediapipe as mp
import numpy as np

# ============================================================================
# 1. CONFIGURATION & SENSITIVITIES (TWEAK THESE)
# ============================================================================
MODEL_PATH = "face_landmarker.task"
CAMERA_INDEX = 0

# Buffers
BUFFER_SIZE_FRAMES = 30       # Approx 1 second at 30fps
CALIBRATION_FRAMES = 45       # 1.5 seconds

# Quality Thresholds
MIN_FACE_SIZE_RATIO = 0.15    # Face bounding box must be at least 15% of frame width
MAX_ROTATION_ANGLE = 35.0     # Degrees. Max estimated yaw/pitch to accept frame
MAX_LANDMARK_JUMP = 0.1       # Max movement (normalized screen space) between frames

# --- TWEAK DECISION SENSITIVITY HERE ---
# At what deviation from baseline do we trigger POSSIBLE_ASYMMETRY?
# These are absolute difference thresholds compared to the personal baseline median.
ASYM_THRESHOLD_EYE = 0.08      # Absolute difference in eye openness ratio
ASYM_THRESHOLD_MOUTH = 0.08    # Absolute difference in mouth tilt/span geometry
ASYM_THRESHOLD_BLENDSHAPE = 0.15 # Absolute difference in MediaPipe blendshape scores (0-1 scale)

# ============================================================================
# 2. HELPER MATH & INDICES
# ============================================================================
# Left/Right from the PERSPECTIVE OF THE IMAGE (which is mirrored)
# Since we cv2.flip(frame, 1) to mirror, the left side of image = left side of user
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
LEFT_EYE_UPPER = 159
LEFT_EYE_LOWER = 145

RIGHT_EYE_OUTER = 362
RIGHT_EYE_INNER = 263
RIGHT_EYE_UPPER = 386
RIGHT_EYE_LOWER = 374

LEFT_MOUTH_CORNER = 61
RIGHT_MOUTH_CORNER = 291
UPPER_LIP_CENTER = 13
LOWER_LIP_CENTER = 14
NOSE_TIP = 1
FACE_LEFT_EDGE = 234
FACE_RIGHT_EDGE = 454
FACE_TOP_EDGE = 10
FACE_BOTTOM_EDGE = 152

def dist_2d(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def midpoint(p1, p2):
    return ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

# ============================================================================
# 3. FEATURE EXTRACTION (SENSOR LAYER)
# ============================================================================
def extract_features(landmarks, blendshapes, w, h):
    """
    Extracts raw asymmetry-related features from landmarks and blendshapes.
    Returns: points dict, features dict, face_center (x,y), face_width, pose dict
    """
    def px(idx):
        lm = landmarks[idx]
        return (lm.x * w, lm.y * h)
    
    # Extract commonly used UI and math points
    p = {
        "le_outer": px(LEFT_EYE_OUTER), "le_inner": px(LEFT_EYE_INNER),
        "le_upper": px(LEFT_EYE_UPPER), "le_lower": px(LEFT_EYE_LOWER),
        "re_outer": px(RIGHT_EYE_OUTER), "re_inner": px(RIGHT_EYE_INNER),
        "re_upper": px(RIGHT_EYE_UPPER), "re_lower": px(RIGHT_EYE_LOWER),
        "m_left": px(LEFT_MOUTH_CORNER), "m_right": px(RIGHT_MOUTH_CORNER),
        "lip_up": px(UPPER_LIP_CENTER), "lip_down": px(LOWER_LIP_CENTER),
        "nose": px(NOSE_TIP),
        "face_l": px(FACE_LEFT_EDGE), "face_r": px(FACE_RIGHT_EDGE),
        "face_t": px(FACE_TOP_EDGE), "face_b": px(FACE_BOTTOM_EDGE)
    }

    face_center = midpoint(p["face_r"], p["face_l"])
    face_width = dist_2d(p["face_l"], p["face_r"])
    face_height = dist_2d(p["face_t"], p["face_b"])

    # Blendshape Features
    bs_dict = {b.category_name: b.score for b in blendshapes}
    
    # Store raw differences (Left minus Right) to track asymmetric pulling/drooping. 
    # Blendshapes are 3D-aware and far more robust to head rotation than raw 2D pixel math.
    feat = {
        "bs_blink_diff": bs_dict.get('eyeBlinkLeft', 0) - bs_dict.get('eyeBlinkRight', 0),
        "bs_squint_diff": bs_dict.get('eyeSquintLeft', 0) - bs_dict.get('eyeSquintRight', 0),
        "bs_smile_diff": bs_dict.get('mouthSmileLeft', 0) - bs_dict.get('mouthSmileRight', 0),
        "bs_frown_diff": bs_dict.get('mouthFrownLeft', 0) - bs_dict.get('mouthFrownRight', 0),
        "bs_stretch_diff": bs_dict.get('mouthStretchLeft', 0) - bs_dict.get('mouthStretchRight', 0),
        "bs_press_diff": bs_dict.get('mouthPressLeft', 0) - bs_dict.get('mouthPressRight', 0),
        # Tongue out isn't natively Left vs Right, but tracking absolute protrusion 
        # is a key indicator of neurological issues.
        "bs_tongue": bs_dict.get('tongueOut', 0)
    }
    
    # Calculate simple pose heuristic (yaw/pitch estimate based on nose tip vs face edges)
    # 0 = center, negative = turned left, positive = turned right
    yaw_ratio = (p["nose"][0] - face_center[0]) / face_width
    pitch_ratio = (p["nose"][1] - midpoint(p["le_inner"], p["re_inner"])[1]) / face_height
    
    pose = {"yaw": yaw_ratio * 100, "pitch": pitch_ratio * 100} # Rough degrees proxy
    
    return p, feat, face_center, face_width, pose


# ============================================================================
# 4. NOISE REDUCTION & QUALITY CHECKS (SMOOTHING LAYER)
# ============================================================================
def check_frame_quality(face_width, frame_w, pose, curr_center, prev_center):
    """
    Returns (is_good, reason_str).
    If is_good is False, this frame is rejected and not added to the buffer.
    Helps prevent false positives from turning head, walking away, or camera glitches.
    """
    if face_width < MIN_FACE_SIZE_RATIO * frame_w:
        return False, "Face too small to track accurately"
        
    if abs(pose["yaw"]) > MAX_ROTATION_ANGLE or abs(pose["pitch"]) > MAX_ROTATION_ANGLE:
        return False, f"Face too rotated (Yaw:{pose['yaw']:.0f} Pitch:{pose['pitch']:.0f})"
        
    if prev_center is not None:
        # Distance center moved relative to frame width
        jump = dist_2d(curr_center, prev_center) / frame_w
        if jump > MAX_LANDMARK_JUMP:
            return False, "Unstable tracking (sudden jump)"
            
    return True, "Good tracking"

def build_summary(frame_buffer):
    """
    Takes a deque of valid frame feature dicts and summarizes them.
    Using median smooths out sudden single-frame bad predictions without dragging the EMA.
    Using IQR tracks personal variability.
    """
    if not frame_buffer:
        return None
        
    summary = {}
    keys = frame_buffer[0].keys()
    
    for k in keys:
        values = [f[k] for f in frame_buffer]
        # Store median value, and IQR (Interquartile Range) for variability spread
        summary[k] = {
            "median": float(np.median(values)), 
            "iqr": float(np.percentile(values, 75) - np.percentile(values, 25))
        }
        
    return summary

# ============================================================================
# 5. DECISION AGENT PROCESS
# ============================================================================
def evaluate_asymmetry(summary, baseline):
    """
    The Decision Agent. Acts as a strict judge over the summarized data vs baseline.
    Returns standard JSON structure: {"decision": str, "confidence": float, "reason": str}
    """
    if not summary:
        return {"decision": "BAD_INPUT", "confidence": 1.0, "reason": "No valid recent frames"}
        
    if not baseline:
        return {"decision": "UNCERTAIN", "confidence": 0.0, "reason": "Waiting for resting calibration"}
        
    anomalies = []
    total_signal_strength = 0.0
    
    # 1. Evaluate Blendshape Checks
    bs_keys = ["bs_blink_diff", "bs_squint_diff", "bs_smile_diff", "bs_frown_diff", "bs_stretch_diff", "bs_press_diff", "bs_tongue"]
    bs_strongest = 0.0
    
    for k in bs_keys:
        d_bs = abs(summary[k]["median"] - baseline[k]["median"])
        if d_bs > ASYM_THRESHOLD_BLENDSHAPE:
            clean_name = k.replace("bs_", "").replace("_diff", "")
            anomalies.append(clean_name)
            # Add proportion over threshold
            bs_strongest = max(bs_strongest, d_bs / ASYM_THRESHOLD_BLENDSHAPE)
    
    total_signal_strength += bs_strongest
    
    # 3. Agent Conclusion
    if len(anomalies) > 0:
        # Detected Asymmetry. Base confidence on how strong the signals are over the thresholds.
        # If signal strength is exactly 1.0 (just passed threshold limit), confidence is around 50%.
        # Caps exactly at 0.95.
        conf = clamp(total_signal_strength / (len(anomalies) + 0.5), 0.3, 0.95)
        return {
            "decision": "POSSIBLE_ASYMMETRY",
            "confidence": conf,
            "reason": f"Detected deviance in: {', '.join(anomalies)}"
        }
    else:
        # Normal Baseline Range.
        # If variability (IQR) of current buffer is very high, dropping user's confidence
        avg_iqr = sum([summary[k]["iqr"] for k in bs_keys]) / len(bs_keys)
        # Assuming IQR goes from 0.0 (still) to around 0.3 (moving face parts rapidly)
        conf = clamp(1.0 - (avg_iqr * 2.0), 0.1, 0.99)
        return {
            "decision": "NORMAL",
            "confidence": conf,
            "reason": "Features match personal resting baseline."
        }


# ============================================================================
# 6. UI OVERLAY DRAWING
# ============================================================================
def put_text(frame, text, y, color=(255, 255, 255), scale=0.65, thickness=2):
    cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

def draw_face_points(frame, points, color=(0, 255, 255)):
    for name, p in points.items():
        if "face" not in name: # skip bounding box points to avoid screen clutter
            cv2.circle(frame, (int(p[0]), int(p[1])), 2, color, -1)


# ============================================================================
# 7. MAIN EVENT LOOP
# ============================================================================
def main():
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,
    )

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    # State tracking variables
    frame_buffer = deque(maxlen=BUFFER_SIZE_FRAMES)
    calib_buffer = deque(maxlen=CALIBRATION_FRAMES)
    
    baseline = None
    is_calibrating = False
    prev_face_center = None

    with FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Process frame for MediaPipe
            frame = cv2.flip(frame, 1) # Mirror UI view
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(time.monotonic() * 1000)
            
            result = landmarker.detect_for_video(mp_image, ts_ms)

            # Default to tracking failure JSON response structure
            agent_output = {"decision": "BAD_INPUT", "confidence": 0.0, "reason": "No face detected"}

            if result.face_landmarks and result.face_blendshapes:
                if len(result.face_landmarks) > 1:
                    agent_output = {"decision": "BAD_INPUT", "confidence": 1.0, "reason": "More than one face detected"}
                else:
                    lms = result.face_landmarks[0]
                    bs = result.face_blendshapes[0]
                    
                    points, features, curr_center, face_w, pose = extract_features(lms, bs, w, h)
                    draw_face_points(frame, points)
                    
                    # - STAGE 2: Noise Reduction Layer Check
                    is_good, q_reason = check_frame_quality(face_w, w, pose, curr_center, prev_face_center)
                    prev_face_center = curr_center
                    
                    if not is_good:
                        agent_output = {"decision": "BAD_INPUT", "confidence": 0.8, "reason": f"Tracking issue: {q_reason}"}
                    else:
                        # - STAGE 3: Handle Calibration state
                        if is_calibrating:
                            calib_buffer.append(features)
                            if len(calib_buffer) >= CALIBRATION_FRAMES:
                                baseline = build_summary(calib_buffer)
                                is_calibrating = False
                                frame_buffer.clear() # clear recent history on new baseline
                            
                            agent_output = {
                                "decision": "UNCERTAIN", 
                                "confidence": 0.0, 
                                "reason": f"Calibrating resting baseline: {len(calib_buffer)}/{CALIBRATION_FRAMES}"
                            }
                        else:
                            # - STAGE 4: Normal Monitoring / Summary Builder
                            frame_buffer.append(features)
                            
                            if baseline is None:
                                agent_output = {
                                    "decision": "UNCERTAIN", 
                                    "confidence": 0.0, 
                                    "reason": "Press 'C' to set resting baseline"
                                }
                            else:
                                summary = build_summary(frame_buffer)
                                
                                # Process through Decision Agent
                                agent_output = evaluate_asymmetry(summary, baseline)

            # ==================================================
            # RENDER UI
            # ==================================================
            dec = agent_output["decision"]
            conf = agent_output["confidence"]
            rsn = agent_output["reason"]
            
            # Change UI Color based on Agent string
            if dec == "NORMAL": dec_color = (0, 255, 0) # Green
            elif dec == "POSSIBLE_ASYMMETRY": dec_color = (0, 0, 255) # Red
            elif dec == "UNCERTAIN": dec_color = (0, 255, 255) # Yellow
            else: dec_color = (150, 150, 150) # Gray/BAD_INPUT
            
            put_text(frame, f"Decision: {dec}", 35, dec_color, scale=0.85, thickness=2)
            put_text(frame, f"Confidence: {conf:.2f}", 65, dec_color, scale=0.7)
            put_text(frame, f"Reason: {rsn}", 95, (200, 200, 255), scale=0.55, thickness=1)
            
            # Bottom UI Banner
            if is_calibrating:
                cv2.rectangle(frame, (0, h-40), (w, h), (0, 165, 255), -1)
                put_text(frame, "KEEP FACE RELAXED. CALIBRATING...", h - 15, (0, 0, 0), scale=0.6, thickness=2)
            elif baseline is not None:
                put_text(frame, "Baseline ACTIVE. Press 'R' to clear. | Q=Quit", h - 20, (200, 255, 200), scale=0.55, thickness=1)
            else:
                put_text(frame, "NO BASELINE. Press 'C' to start. | Q=Quit", h - 20, (0, 255, 255), scale=0.55, thickness=1)
                
            cv2.imshow("Face Asymmetry Decision Agent", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("c") and not is_calibrating:
                is_calibrating = True
                baseline = None
                calib_buffer.clear()
            elif key == ord("r"):
                is_calibrating = False
                baseline = None
                frame_buffer.clear()
            elif key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()