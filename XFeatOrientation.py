import sys
import time
import cv2
import torch
import threading
import numpy as np
from modules.xfeat import XFeat
import argparse

p = argparse.ArgumentParser()
p.add_argument("--ref", 
               help="Path to reference gate image") #TODO: set default=[as a backup]
args = p.parse_args()

# ══════════════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════════════

REF_IMAGE_PATH = args.ref
CAMERA_INDEX = 0 # Channel for Phone Camera
WIDTH, HEIGHT = 640, 480
MAX_KPTS = 2048
TOLERANCE = 0.08
RANSAC_THR = 4.0
MIN_INLIERS = 30

COLOR_MATCH = (0, 255, 255)
COLOR_POLY = (0, 165, 255)
COLOR_OK = (50, 220, 50)
COLOR_WARN = (0, 120, 255)
COLOR_INFO = (255, 200, 0)

# ══════════════════════════════════════════════════════════════════════════════
# Threaded Video Ingestion
# ══════════════════════════════════════════════════════════════════════════════
class FrameGrabber(threading.Thread):
    """Decouples camera IO read bottlenecks from the main CV processing thread."""
    def __init__(self, index, w, h):
        super().__init__()
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        ret, self.frame = self.cap.read()
        if not ret or self.frame is None:
            sys.exit(f"[ERROR] Unable to access camera device index: {index}")
        self._lock = threading.Lock()
        self.running = False

    def run(self):
        self.running = True
        while self.running:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                with self._lock:
                    self.frame = frame
            time.sleep(0.005)

    def get_frame(self):
        with self._lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running = False
        if self.cap.isOpened():
            self.cap.release()

# ══════════════════════════════════════════════════════════════════════════════
# Signal Processing & Layout Math
# ══════════════════════════════════════════════════════════════════════════════
def enhance_underwater(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.merge((clahe.apply(l), a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def compute_alignment(H, ref_w, ref_h, frame_w, tolerance=TOLERANCE):
    """Use the known homography matrix and corner coordinates of the 
    reference gate to calculate how the corners have been translated.
    For lateral, compare distance from cameras center to gate's center. 
    For yaw, compare the heights of the gate posts (difference in the corner coords)"""

    corners_ref = np.array([
        [0, 0], [ref_w, 0], [ref_w, ref_h], [0, ref_h]
    ], dtype=np.float32).reshape(-1, 1, 2)

    warped_corners = cv2.perspectiveTransform(corners_ref, H)
    tl, tr, br, bl = warped_corners[:, 0, :] # top left, top right, bottom right, bottom left

    h_left = np.linalg.norm(tl - bl)
    h_right = np.linalg.norm(tr - br)

    # Symmetrical log-ratio scaling prevents noise jitter
    yaw_signal = np.log(h_left / max(h_right, 1e-6))

    gate_mid = np.mean(warped_corners[:, 0, 0])
    cx = frame_w / 2.0
    lateral_shift = gate_mid - cx
    lat_thresh = cx * tolerance

    # Note: this only directs the robot on how to move. It doesn't display what the current state is.
    cmd_yaw = "HEAD-ON (YAW OK)" if abs(yaw_signal) <= tolerance else ("ROTATE LEFT" if yaw_signal > 0 else "ROTATE RIGHT")
    cmd_strafe = "CENTERED" if abs(lateral_shift) <= lat_thresh else ("STRAFE RIGHT" if lateral_shift > 0 else "STRAFE LEFT")
    status = "ALIGNED ✓" if (abs(yaw_signal) <= tolerance and abs(lateral_shift) <= lat_thresh) else "ALIGNING..."

    return dict(
        yaw_signal=yaw_signal,
        lateral_shift=lateral_shift,
        cmd_yaw=cmd_yaw,
        cmd_strafe=cmd_strafe,
        status=status,
        warped_corners=warped_corners
    )

def draw_dashboard(canvas, aln):
    h, w = canvas.shape[:2]
    panel_h = 130
    y0 = h - panel_h

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, y0), (w, h), (10, 10, 10), -1)

    # draw the center of the SCREEN for debugging lateral readings
    cv2.circle(overlay, (w//2, h//2), 5, (0,255,0), 5)

    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    def put(text, x, y, color, scale=0.65, thickness=1):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

    status_col = COLOR_OK if "✓" in aln["status"] else COLOR_WARN
    put(f"STATUS: {aln['status']}", 16, y0 + 28, status_col, 0.70, 2)
    put(f"CMD YAW:    {aln['cmd_yaw']}", 16, y0 + 56, COLOR_INFO)
    put(f"CMD STRAFE: {aln['cmd_strafe']}", 16, y0 + 82, COLOR_INFO)
    put(f"yaw_signal={aln['yaw_signal']:+.3f}", 16, y0 + 110, (160, 160, 160), 0.47)

    # Lateral Bar Graph Rendering
    bar_y, bar_x0, bar_x1 = y0 + 38, w - 220, w - 30
    bar_mid = (bar_x0 + bar_x1) // 2
    cv2.line(canvas, (bar_x0, bar_y), (bar_x1, bar_y), (70, 70, 70), 3)
    norm = np.clip(aln["lateral_shift"] / (w / 2.0), -1.0, 1.0)
    ind_x = int(bar_mid + norm * (bar_x1 - bar_mid))
    cv2.circle(canvas, (ind_x, bar_y), 9, COLOR_INFO, -1, cv2.LINE_AA)

# ══════════════════════════════════════════════════════════════════════════════
# Execution Orchestrator
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    ref_frame = cv2.imread(REF_IMAGE_PATH)
    if ref_frame is None:
        sys.exit(f"[ERROR] Static reference path empty: {REF_IMAGE_PATH}")

    # Force baseline resolution configurations
    ref_frame = cv2.resize(ref_frame, (WIDTH, HEIGHT))
    ref_enh = enhance_underwater(ref_frame)
    ref_h, ref_w = ref_enh.shape[:2]

    print("[INFO] Initializing PyTorch XFeat Backend Context...")
    xfeat = XFeat(top_k=MAX_KPTS)

    # Cache target map features instantly outside execution loops
    print("[INFO] Pre-computing static reference structural maps...")
    with torch.no_grad():
        ref_precomp = xfeat.detectAndCompute(ref_enh)[0]

    # Boot IO Thread context
    grabber = FrameGrabber(index=CAMERA_INDEX, w=WIDTH, h=HEIGHT)
    grabber.start()
    time.sleep(0.5) # Wait for buffer initialization

    window_title = "RoboSub XFeat Orientation Alignment Dashboard"
    cv2.namedWindow(window_title, cv2.WINDOW_AUTOSIZE)

    time_history = []
    print("[INFO] Subsystem pipeline nominal. Operational loops running. Press 'q' to kill.")

    while True:
        t_start = time.time()
        live_raw = grabber.get_frame()
        if live_raw is None: continue

        #live_raw = cv2.flip(live_raw, 1) if need to flip the camera

        live_enh = enhance_underwater(live_raw)
        canvas = live_raw.copy()

        # Vector Extraction Loop
        with torch.no_grad():
            live_features = xfeat.detectAndCompute(live_enh)[0]

            # Direct feature description matching tensor extraction
            idx0, idx1 = xfeat.match(ref_precomp['descriptors'], live_features['descriptors'], 0.82)
            points_ref = ref_precomp['keypoints'][idx0].cpu().numpy()
            points_live = live_features['keypoints'][idx1].cpu().numpy()

        # find homography matrix; H is 3x3 matrix, inlier_mask is a binary sequence indicating which points are inliers/outliers
        if len(points_ref) >= 10:
            H, inlier_mask = cv2.findHomography(
                points_ref, points_live,
                cv2.USAC_MAGSAC,
                RANSAC_THR,
                maxIters=800,
                confidence=0.99
            )

            if H is not None:
                inlier_mask = inlier_mask.flatten() > 0

                if inlier_mask.sum() >= MIN_INLIERS:
                    # Isolate consensus points
                    valid_live = points_live[inlier_mask]
                    for pt in valid_live:
                        cv2.circle(canvas, (int(pt[0]), int(pt[1])), 2, COLOR_MATCH, -1)

                    # Orientation calculation & overlay rendering
                    aln_metrics = compute_alignment(H, ref_w, ref_h, WIDTH)
                    cv2.polylines(canvas, [np.int32(aln_metrics['warped_corners'])], True, COLOR_POLY, 3, cv2.LINE_AA)
                    draw_dashboard(canvas, aln_metrics)
                else:
                    # Not enough inlier points to compute homography
                    cv2.putText(canvas, "LOW INLIER CONSENSUS COUNTS", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_WARN, 2)
            else:
                cv2.putText(canvas, "HOMOGRAPHY MATRIX DIED", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_WARN, 2)
        else:
            cv2.putText(canvas, "CRITICAL DETECTOR FAULT: NO KEY CORRELATIONS", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_WARN, 2)

        # Performance Monitoring
        time_history.append(time.time() - t_start)
        if len(time_history) > 30: time_history.pop(0)
        current_fps = 1.0 / np.mean(time_history)

        cv2.putText(canvas, f"Pipeline FPS: {current_fps:.1f}", (WIDTH - 190, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_OK, 1, cv2.LINE_AA)

        cv2.imshow(window_title, canvas)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print("[INFO] Shutting down processing dependencies safely...")
    grabber.stop()
    cv2.destroyAllWindows()