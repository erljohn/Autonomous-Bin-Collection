import cv2
import numpy as np
import onnxruntime as ort
import time
import sys
import threading
import serial
from flask import Flask, Response

try:
    from picamera2 import Picamera2
except ImportError:
    print("Warning: picamera2 not found.")

app = Flask(__name__)

MODEL_PATH   = "best.onnx"
IMG_SIZE     = 320    # Matched to best.onnx input size
CONF_THRESH  = 0.15   # Lowered from 0.35 to detect far-away balls
NMS_THRESH   = 0.45
FW, FH       = 640, 480

# ── Color Filter Settings ────────────────────────────────────────────────────
# Set TARGET_COLOR to limit detection to one ball color.
# Options: "Orange", "Yellow", "White", "Pink", "Blue", "All"
TARGET_COLOR = "Orange"
H_TOL = 12   # Hue tolerance
S_TOL = 40   # Saturation tolerance
V_TOL = 40   # Value/brightness tolerance
# ─────────────────────────────────────────────────────────────────────────────

COLOR_PROFILES = {
    "Orange": {"lower": np.array([5,  120, 120]), "upper": np.array([20, 255, 255]), "bgr": (0, 100, 255)},
    "Yellow": {"lower": np.array([21,  80, 120]), "upper": np.array([35, 255, 255]), "bgr": (0, 230, 230)},
    "White":  {"lower": np.array([0,    0, 180]), "upper": np.array([180, 60, 255]), "bgr": (220, 220, 220)},
    "Pink":   {"lower": np.array([140, 50, 150]), "upper": np.array([170, 255, 255]), "bgr": (200, 100, 220)},
    "Blue":   {"lower": np.array([100, 80,  80]), "upper": np.array([130, 255, 255]), "bgr": (255, 100, 0)},
}

# --- Global Variables for Multithreading ---
latest_frame = None
latest_dets = []
latest_fps = 0.0
frame_lock = threading.Lock()

# --- Serial Port Setup ---
try:
    ser = serial.Serial('/dev/ttyUSB0', 115200, timeout=1)
    print("Serial connected on /dev/ttyUSB0")
except Exception as e:
    print("Serial connection failed:", e)
    ser = None

last_cmd_char = None
def send_serial(char_byte):
    global last_cmd_char
    if char_byte != last_cmd_char:
        if ser and ser.is_open:
            try:
                ser.write(char_byte)
            except Exception:
                pass
        last_cmd_char = char_byte
# -------------------------------------------

def preprocess(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(np.transpose(img, (2, 0, 1)), axis=0)

def postprocess(output, conf_thresh, nms_thresh):
    raw = output[0]
    if raw.ndim == 3:
        raw = raw[0]
    preds = raw.transpose(1, 0)
    
    cx, cy, w, h = preds[:,0], preds[:,1], preds[:,2], preds[:,3]
    conf = preds[:,4]
    mask = conf >= conf_thresh
    cx, cy, w, h, conf = cx[mask], cy[mask], w[mask], h[mask], conf[mask]
    
    if len(conf) == 0: return []
        
    sx, sy = FW / IMG_SIZE, FH / IMG_SIZE
    x1 = ((cx - w/2) * sx).astype(int)
    y1 = ((cy - h/2) * sy).astype(int)
    x2 = ((cx + w/2) * sx).astype(int)
    y2 = ((cy + h/2) * sy).astype(int)
    
    boxes = np.stack([x1, y1, x2, y2], axis=1).tolist()
    scores = conf.tolist()
    indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, nms_thresh)
    
    if len(indices) == 0: return []
    return [(boxes[i], scores[i]) for i in indices.flatten()]

def detect_color(frame, x1, y1, x2, y2):
    """Detect ball color using HSV with tolerance. Returns (name, bgr_color, pixel_count)."""
    roi = frame[max(0,y1):y2, max(0,x1):x2]
    if roi.size == 0: return "Unknown", (200, 200, 200), 0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    best_name, best_bgr, best_count = "Unknown", (200, 200, 200), 0
    profiles = {TARGET_COLOR: COLOR_PROFILES[TARGET_COLOR]} if TARGET_COLOR != "All" else COLOR_PROFILES
    for name, p in profiles.items():
        lo = np.clip(p["lower"].astype(int) - [H_TOL, S_TOL, V_TOL], 0, 255).astype(np.uint8)
        hi = np.clip(p["upper"].astype(int) + [H_TOL, S_TOL, V_TOL], 0, 255).astype(np.uint8)
        c = cv2.countNonZero(cv2.inRange(hsv, lo, hi))
        if c > best_count:
            best_count = c
            best_name = name
            best_bgr = p["bgr"]
    return best_name, best_bgr, best_count

def is_target_color(frame, x1, y1, x2, y2, min_pixels=4):
    """Returns True only if the detection box contains the target color."""
    name, bgr, count = detect_color(frame, x1, y1, x2, y2)
    if TARGET_COLOR == "All":
        return True, name, bgr
    return (name == TARGET_COLOR and count >= min_pixels), name, bgr

def draw_center_reticle(frame, fw, fh):
    cx, cy = fw//2, fh//2
    # Very small, precise crosshair for robot targeting
    size  = 10
    gap   = 3
    thick = 1
    color = (180, 180, 180)
    cv2.line(frame, (cx-size, cy), (cx-gap, cy), color, thick, cv2.LINE_AA)
    cv2.line(frame, (cx+gap,  cy), (cx+size, cy), color, thick, cv2.LINE_AA)
    cv2.line(frame, (cx, cy-size), (cx, cy-gap), color, thick, cv2.LINE_AA)
    cv2.line(frame, (cx, cy+gap),  (cx, cy+size), color, thick, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 2, color, -1, cv2.LINE_AA)

def draw_steering_arrows(frame, ball_cx, ball_cy, fw, fh, threshold=None):
    if threshold is None:
        threshold = 20  # Tight LOCKED zone
    frame_cx, frame_cy = fw//2, fh//2
    dx, dy = ball_cx - frame_cx, ball_cy - frame_cy
    # Scale all drawing elements proportionally to frame width
    scale     = fw / 320.0
    margin    = int(30 * scale)
    font_sc   = max(0.25, 0.4 * scale)
    thickness = max(1, int(2 * scale))
    lock_r    = max(8, int(20 * scale))
    color     = (0, 200, 255)
    if abs(dx) < threshold and abs(dy) < threshold:
        cv2.circle(frame, (frame_cx, frame_cy), lock_r, (0,255,80), 1, cv2.LINE_AA)
        cv2.putText(frame, "LOCKED", (frame_cx - int(25*scale), frame_cy + int(30*scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_sc, (0,255,80), thickness, cv2.LINE_AA)
        return
    arrow_len = max(10, int(20 * scale))
    if dx < -threshold:
        cv2.arrowedLine(frame,(margin+arrow_len,frame_cy),(margin,frame_cy),color,thickness,cv2.LINE_AA,tipLength=0.4)
        cv2.putText(frame,"LEFT",(margin+arrow_len+2,frame_cy+4),cv2.FONT_HERSHEY_SIMPLEX,font_sc,color,thickness,cv2.LINE_AA)
    if dx > threshold:
        cv2.arrowedLine(frame,(fw-margin-arrow_len,frame_cy),(fw-margin,frame_cy),color,thickness,cv2.LINE_AA,tipLength=0.4)
        cv2.putText(frame,"RIGHT",(fw-margin-arrow_len-int(35*scale),frame_cy+4),cv2.FONT_HERSHEY_SIMPLEX,font_sc,color,thickness,cv2.LINE_AA)
    if dy < -threshold:
        cv2.arrowedLine(frame,(frame_cx,margin+arrow_len),(frame_cx,margin),color,thickness,cv2.LINE_AA,tipLength=0.4)
        cv2.putText(frame,"UP",(frame_cx+4,margin+arrow_len),cv2.FONT_HERSHEY_SIMPLEX,font_sc,color,thickness,cv2.LINE_AA)
    if dy > threshold:
        cv2.arrowedLine(frame,(frame_cx,fh-margin-arrow_len),(frame_cx,fh-margin),color,thickness,cv2.LINE_AA,tipLength=0.4)
        cv2.putText(frame,"DOWN",(frame_cx+4,fh-margin-2),cv2.FONT_HERSHEY_SIMPLEX,font_sc,color,thickness,cv2.LINE_AA)
    cv2.line(frame,(frame_cx,frame_cy),(ball_cx,ball_cy),color,1,cv2.LINE_AA)


# --- BACKGROUND INFERENCE THREAD ---
def inference_loop():
    global latest_frame, latest_dets, latest_fps
    
    print("Loading ONNX model:", MODEL_PATH)
    try:
        sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        print("Model loaded! Inference thread started.")
    except Exception as e:
        print("Error loading model:", e)
        return

    frames_processed = 0
    t0 = time.time()
    
    while True:
        with frame_lock:
            frame_to_process = latest_frame.copy() if latest_frame is not None else None

        if frame_to_process is None:
            time.sleep(0.01)
            continue

        # Run Inference
        blob = preprocess(frame_to_process)
        output = sess.run(None, {inp_name: blob})
        dets = postprocess(output, CONF_THRESH, NMS_THRESH)
        
        frames_processed += 1
        if frames_processed % 10 == 0:
            latest_fps = 10 / (time.time() - t0)
            t0 = time.time()

        with frame_lock:
            latest_dets = dets
# ------------------------------------


# --- CAMERA / WEB STREAMING ---
def generate_frames():
    global latest_frame, latest_dets, latest_fps
    
    print("Starting picamera2...")
    try:
        picam = Picamera2()
        config = picam.create_preview_configuration(main={"format": "BGR888", "size": (FW, FH)})
        picam.configure(config)
        picam.start()
        time.sleep(1)  # Let AWB settle
        # Lock AWB after warmup for consistent color
        picam.set_controls({"AwbEnable": False, "ColourGains": (1.6, 1.4)})
    except Exception as e:
        print("Camera error:", e)
        return
        
    lost_frames = 0
    MAX_LOST_FRAMES = 5  # Keep sending last command for up to 5 frames (~0.5s)
    
    while True:
        try:
            frame = picam.capture_array()
            # Fix "Smurf" colors: picamera2 returns RGB, but OpenCV needs BGR
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        except Exception:
            continue
            
        with frame_lock:
            latest_frame = frame.copy()   # Store UNROTATED for inference
            current_dets = list(latest_dets)
            current_fps = latest_fps

        # Draw all overlays on display_frame — only show target color matches
        display_frame = frame.copy()
        # Filter dets by target color
        matched_dets = []
        for det in current_dets:
            (x1,y1,x2,y2), conf = det
            ok, cname, cbgr = is_target_color(display_frame, x1, y1, x2, y2)
            if ok:
                matched_dets.append((det, cname, cbgr))
        
        if matched_dets:
            areas = [(b[2]-b[0])*(b[3]-b[1]) for (b,_),_,_ in matched_dets]
            idx = int(np.argmax(areas))
            
            for i, (det, color_name, color_bgr) in enumerate(matched_dets):
                (x1,y1,x2,y2), conf = det
                is_closest = (i == idx)
                box_color = (0, 200, 255) if is_closest else color_bgr
                thickness = 2 if is_closest else 1
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), box_color, thickness)
                prefix = "[C] " if is_closest else ""
                label = f"{prefix}{color_name} {conf:.2f}"
                cv2.putText(display_frame, label, (x1, max(8, y1-3)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, box_color, 1)
                if is_closest:
                    cx, cy = (x1+x2)//2, (y1+y2)//2
                    cv2.drawMarker(display_frame, (cx, cy), box_color, cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)
            
            (x1,y1,x2,y2), _ = matched_dets[idx][0]
            cx, cy = (x1+x2)//2, (y1+y2)//2
            draw_steering_arrows(display_frame, cx, cy, FW, FH)
            
            # Send serial command
            lost_frames = 0
            dx = cx - FW//2
            dy = cy - FH//2
            threshold = 20
            if abs(dx) < threshold and abs(dy) < threshold:
                send_serial(b'F') # LOCKED -> Forward
            elif dx < -threshold:
                send_serial(b'L') # LEFT -> Steer Left
            elif dx > threshold:
                send_serial(b'R') # RIGHT -> Steer Right
            else:
                send_serial(b'F') # Centered horizontally but not vertically
        else:
            lost_frames += 1
            if lost_frames > MAX_LOST_FRAMES:
                send_serial(b'S') # No ball detected for a while, stop
        
        draw_center_reticle(display_frame, FW, FH)
        cv2.putText(display_frame, f"FPS:{current_fps:.1f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        # Encode display frame to JPEG (no rotation — mount camera physically)
        ret, buffer = cv2.imencode('.jpg', display_frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
        if not ret: continue
            
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    # Start inference in a background thread
    inf_thread = threading.Thread(target=inference_loop, daemon=True)
    inf_thread.start()

    print(f"\n==============================================")
    print(f" THREADED LIVE STREAM READY:")
    print(f" http://192.168.1.18:5000")
    print(f"==============================================\n")
    
    app.run(host='0.0.0.0', port=5000, threaded=True)
