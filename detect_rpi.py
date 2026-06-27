import cv2
import numpy as np
import onnxruntime as ort
import time
import sys
import serial

try:
    from picamera2 import Picamera2
except ImportError:
    print("Warning: picamera2 not found. This script requires a Raspberry Pi.")
    sys.exit(1)

MODEL_PATH   = "best.onnx"
IMG_SIZE     = 320
CONF_THRESH  = 0.15   # Lowered from 0.35 to detect far-away balls
NMS_THRESH   = 0.45
FW, FH       = 640, 480

# ── Color Filter Settings ────────────────────────────────────────────────────
TARGET_COLOR = "Orange"
H_TOL = 12
S_TOL = 40
V_TOL = 40
# ─────────────────────────────────────────────────────────────────────────────

COLOR_PROFILES = {
    "Orange": {"lower": np.array([5,  120, 120]), "upper": np.array([20, 255, 255])},
    "Yellow": {"lower": np.array([21,  80, 120]), "upper": np.array([35, 255, 255])},
    "White":  {"lower": np.array([0,    0, 180]), "upper": np.array([180, 60, 255])},
    "Pink":   {"lower": np.array([140, 50, 150]), "upper": np.array([170, 255, 255])},
    "Blue":   {"lower": np.array([100, 80,  80]), "upper": np.array([130, 255, 255])},
}

def preprocess(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    # Frame is already converted to BGR in the main loop, so we convert BGR->RGB for YOLO
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(np.transpose(img, (2, 0, 1)), axis=0)

def postprocess(output, conf_thresh, nms_thresh):
    raw = output[0]
    if raw.ndim == 3: raw = raw[0]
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
    roi = frame[max(0,y1):y2, max(0,x1):x2]
    if roi.size == 0: return "Unknown", 0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    best_name, best_count = "Unknown", 0
    profiles = {TARGET_COLOR: COLOR_PROFILES[TARGET_COLOR]} if TARGET_COLOR != "All" else COLOR_PROFILES
    
    for name, p in profiles.items():
        lo = np.clip(p["lower"].astype(int) - [H_TOL, S_TOL, V_TOL], 0, 255).astype(np.uint8)
        hi = np.clip(p["upper"].astype(int) + [H_TOL, S_TOL, V_TOL], 0, 255).astype(np.uint8)
        c = cv2.countNonZero(cv2.inRange(hsv, lo, hi))
        if c > best_count:
            best_count = c
            best_name = name
    return best_name, best_count

def is_target_color(frame, x1, y1, x2, y2, min_pixels=4):
    name, count = detect_color(frame, x1, y1, x2, y2)
    if TARGET_COLOR == "All": return True, name
    return (name == TARGET_COLOR and count >= min_pixels), name

def get_steering_command(ball_cx, ball_cy, fw, fh):
    threshold = max(5, fw // 10)
    frame_cx, frame_cy = fw // 2, fh // 2
    dx = ball_cx - frame_cx
    dy = ball_cy - frame_cy
    
    if abs(dx) < threshold and abs(dy) < threshold:
        return "LOCKED"
        
    cmds = []
    if dy < -threshold: cmds.append("UP")
    elif dy > threshold: cmds.append("DOWN")
    
    if dx < -threshold: cmds.append("LEFT")
    elif dx > threshold: cmds.append("RIGHT")
    
    return "-".join(cmds)

def main():
    print(f"Loading ONNX model ({IMG_SIZE}px):", MODEL_PATH)
    try:
        sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
    except Exception as e:
        print("Error loading model:", e)
        sys.exit(1)

    print("Opening Serial Port...")
    try:
        ser = serial.Serial('/dev/ttyUSB0', 115200, timeout=1)
        print("Serial connected on /dev/ttyUSB0")
    except Exception as e:
        print("Serial connection failed:", e)
        ser = None

    last_cmd_char = None
    
    def send_serial(char_byte):
        nonlocal last_cmd_char
        if char_byte != last_cmd_char:
            if ser and ser.is_open:
                try:
                    ser.write(char_byte)
                except Exception:
                    pass
            last_cmd_char = char_byte

    print("Starting picamera2...")
    try:
        picam = Picamera2()
        config = picam.create_preview_configuration(main={"format": "BGR888", "size": (FW, FH)})
        picam.configure(config)
        picam.start()
        time.sleep(1) # Let AWB settle
        picam.set_controls({"AwbEnable": False, "ColourGains": (1.6, 1.4)})
    except Exception as e:
        print("Camera error:", e)
        sys.exit(1)

    print("--- HEADLESS DETECTION LOOP STARTED ---")
    frame_count = 0
    t0 = time.time()
    
    lost_frames = 0
    MAX_LOST_FRAMES = 5
    
    try:
        while True:
            try:
                frame = picam.capture_array()
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            except Exception:
                continue
                
            frame_count += 1
            blob = preprocess(frame)
            output = sess.run(None, {inp_name: blob})
            dets = postprocess(output, CONF_THRESH, NMS_THRESH)
            
            # Filter dets by color
            matched_dets = []
            for det in dets:
                (x1,y1,x2,y2), conf = det
                ok, cname = is_target_color(frame, x1, y1, x2, y2)
                if ok:
                    matched_dets.append((det, cname))
            
            if matched_dets:
                areas = [(b[2]-b[0])*(b[3]-b[1]) for (b,_),_ in matched_dets]
                idx = int(np.argmax(areas))
                (x1,y1,x2,y2), conf = matched_dets[idx][0]
                
                cx, cy = (x1+x2)//2, (y1+y2)//2
                cmd = get_steering_command(cx, cy, FW, FH)
                print(f"[DETECTION] Ball: ({cx:3d}, {cy:3d}) | Conf: {conf:.2f} | Cmd: {cmd}")
                
                # Determine serial character
                lost_frames = 0
                if "LOCKED" in cmd:
                    send_serial(b'F')
                elif "LEFT" in cmd:
                    send_serial(b'L')
                elif "RIGHT" in cmd:
                    send_serial(b'R')
                else:
                    send_serial(b'F') # Just UP or DOWN -> drive forward
            else:
                # No ball matched
                lost_frames += 1
                if lost_frames > MAX_LOST_FRAMES:
                    send_serial(b'S')
            
            # Calculate FPS every 10 frames
            if frame_count % 10 == 0:
                fps = 10 / (time.time() - t0)
                sys.stdout.write(f"\r[STATUS] FPS: {fps:.1f}  \n")
                sys.stdout.flush()
                t0 = time.time()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        picam.stop()
        print("Done.")

if __name__ == '__main__':
    main()
