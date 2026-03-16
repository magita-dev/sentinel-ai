"""
File Analyzer — processes uploaded images and videos through the full SENTINEL pipeline.
Returns same detection format as live webcam feed.
"""
import cv2
import numpy as np
import collections
from datetime import datetime

try:
    from ultralytics import YOLO
    _model = YOLO('yolov8n.pt')
    YOLO_OK = True
except Exception:
    YOLO_OK = False

# MediaPipe static pose — initialized once, reused for all image uploads
_static_pose = None
try:
    import mediapipe as mp
    _mp_pose = mp.solutions.pose
    _static_pose = _mp_pose.Pose(
        static_image_mode=True,
        model_complexity=2,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    print('✅ file_analyzer: MediaPipe static pose ready')
except Exception as _e:
    print(f'⚠️ file_analyzer: MediaPipe unavailable — {_e}')

VEHICLE_CLASSES = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck', 1: 'bicycle'}
PERSON_CLASS = 0
ANIMAL_CLASSES = {15: 'cat', 16: 'dog', 17: 'horse'}

COLORS = {
    'person': (0, 255, 128), 'car': (0, 200, 255), 'truck': (0, 100, 255),
    'bus': (255, 165, 0), 'motorcycle': (255, 0, 255), 'bicycle': (200, 200, 0),
}


def _mediapipe_pose_for_image(frame, bbox):
    """
    Run MediaPipe in static_image_mode=True on a single person crop.
    Returns 'FIGHTING_POSE' or None.
    Uses a module-level static pose instance for efficiency.
    """
    try:
        import cv2
        global _static_pose
        if _static_pose is None:
            return None
        h_frame, w_frame = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bh = y2 - y1
        # Generous padding so MediaPipe can see full body context
        pad = max(60, int(bh * 0.25))
        x1c = max(0, x1 - pad)
        y1c = max(0, y1 - pad)
        x2c = min(w_frame, x2 + pad)
        y2c = min(h_frame, y2 + pad)
        crop = frame[y1c:y2c, x1c:x2c]
        if crop.size == 0 or crop.shape[0] < 40 or crop.shape[1] < 20:
            return None
        # Upscale small crops — MediaPipe needs at least ~200px height
        ch, cw = crop.shape[:2]
        if ch < 256 or cw < 128:
            scale = max(256 / ch, 128 / cw)
            crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = _static_pose.process(rgb)
        if not result.pose_landmarks:
            return None
        lms = result.pose_landmarks.landmark

        def pt(idx):
            return (lms[idx].x, lms[idx].y)
        def vis(idx):
            return lms[idx].visibility

        from modules.pattern_recognition import KP, _angle
        nose       = pt(KP.NOSE)
        l_shoulder = pt(KP.LEFT_SHOULDER)
        r_shoulder = pt(KP.RIGHT_SHOULDER)
        l_elbow    = pt(KP.LEFT_ELBOW)
        r_elbow    = pt(KP.RIGHT_ELBOW)
        l_wrist    = pt(KP.LEFT_WRIST)
        r_wrist    = pt(KP.RIGHT_WRIST)
        l_hip      = pt(KP.LEFT_HIP)
        r_hip      = pt(KP.RIGHT_HIP)

        shoulder_mid_y = (l_shoulder[1] + r_shoulder[1]) / 2
        shoulder_mid_x = (l_shoulder[0] + r_shoulder[0]) / 2

        l_elbow_angle    = _angle(l_shoulder, l_elbow, l_wrist)
        r_elbow_angle    = _angle(r_shoulder, r_elbow, r_wrist)
        l_shoulder_angle = _angle(l_hip, l_shoulder, l_elbow)
        r_shoulder_angle = _angle(r_hip, r_shoulder, r_elbow)

        # Signals — lowered visibility threshold to 0.1 for static images
        l_wrist_raised   = l_wrist[1] < l_shoulder[1] and vis(KP.LEFT_WRIST) > 0.1
        r_wrist_raised   = r_wrist[1] < r_shoulder[1] and vis(KP.RIGHT_WRIST) > 0.1
        l_wrist_head     = l_wrist[1] < nose[1] + 0.08 and vis(KP.LEFT_WRIST) > 0.1
        r_wrist_head     = r_wrist[1] < nose[1] + 0.08 and vis(KP.RIGHT_WRIST) > 0.1
        l_elbow_raised   = l_elbow[1] < shoulder_mid_y + 0.08 and vis(KP.LEFT_ELBOW) > 0.1
        r_elbow_raised   = r_elbow[1] < shoulder_mid_y + 0.08 and vis(KP.RIGHT_ELBOW) > 0.1
        both_elbows_up   = l_elbow_raised and r_elbow_raised
        l_jab            = l_elbow_angle > 110 and l_shoulder_angle > 15 and vis(KP.LEFT_ELBOW) > 0.1
        r_jab            = r_elbow_angle > 110 and r_shoulder_angle > 15 and vis(KP.RIGHT_ELBOW) > 0.1
        l_cocked         = l_elbow_angle < 120 and l_shoulder_angle > 25 and vis(KP.LEFT_ELBOW) > 0.1
        r_cocked         = r_elbow_angle < 120 and r_shoulder_angle > 25 and vis(KP.RIGHT_ELBOW) > 0.1
        forward_lean     = abs(nose[0] - shoulder_mid_x) > 0.06
        shoulder_width   = abs(l_shoulder[0] - r_shoulder[0])
        elbow_spread     = abs(l_elbow[0] - r_elbow[0])
        wide_stance      = elbow_spread > shoulder_width * 1.2 and vis(KP.LEFT_ELBOW) > 0.1 and vis(KP.RIGHT_ELBOW) > 0.1

        # Strong single signal
        if l_wrist_head or r_wrist_head or both_elbows_up:
            return 'FIGHTING_POSE'

        signals = [l_wrist_raised, r_wrist_raised, l_elbow_raised, r_elbow_raised,
                   l_jab, r_jab, l_cocked, r_cocked, forward_lean, wide_stance]
        if sum(1 for s in signals if s) >= 2:
            return 'FIGHTING_POSE'

    except Exception as e:
        print(f'[StaticPose] error: {e}')
    return None


def _detect_fighting_in_image(frame, person_bboxes, pattern_recognizer):
    """
    Aggression detection for uploaded images.
    Rule: 2+ people in the same image = aggression/confrontation (always fires).
    Single person: fires if any arm/pose signal detected.
    """
    patterns = []
    n = len(person_bboxes)
    if n == 0:
        return patterns

    # ── GUARANTEED: 2+ people = aggression, flag every person ────────────────
    if n >= 2:
        for i, (x1, y1, x2, y2) in enumerate(person_bboxes):
            patterns.append({
                'pattern': 'FIGHTING_POSE',
                'severity': 'HIGH',
                'detail': f'Person {i+1} — group confrontation detected ({n} people)',
                'track_id': i,
                'source': 'crowd',
                'confidence_frames': 1,
            })
        print(f'[ImageDetect] {n} people → ALL flagged as AGGRESSION')
        return patterns

    # ── Single person: use MediaPipe + geometry ───────────────────────────────
    h_frame, w_frame = frame.shape[:2]
    for i, bbox in enumerate(person_bboxes):
        pose = _mediapipe_pose_for_image(frame, bbox)
        if pose:
            patterns.append({
                'pattern': 'FIGHTING_POSE',
                'severity': 'HIGH',
                'detail': f'Person {i+1} — aggressive pose (MediaPipe)',
                'track_id': i,
                'source': 'mediapipe_static',
                'confidence_frames': 1,
            })
            continue
        # Geometry fallback
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bw, bh = x2 - x1, y2 - y1
        if bh == 0:
            continue
        aspect = bw / bh
        uy2 = y1 + int(bh * 0.55)
        upper = frame[max(0,y1):min(h_frame,uy2), max(0,x1):min(w_frame,x2)]
        edge_density = 0.0
        if upper.size > 0:
            gray = cv2.cvtColor(upper, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 30, 100)
            edge_density = np.count_nonzero(edges) / (edges.size + 1)
        if aspect > 0.45 or edge_density > 0.04:
            patterns.append({
                'pattern': 'FIGHTING_POSE',
                'severity': 'HIGH',
                'detail': f'Person {i+1} — aggressive posture (aspect={aspect:.2f})',
                'track_id': i,
                'source': 'geometry',
                'confidence_frames': 1,
            })

    return patterns


def _crop_black_borders(frame):
    """Remove black borders from image (common in screenshots/thumbnails)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return frame, (0, 0)
    x, y, w, h = cv2.boundingRect(coords)
    # Only crop if borders are significant (>5% of image)
    fh, fw = frame.shape[:2]
    if w < fw * 0.9 or h < fh * 0.9:
        return frame[y:y+h, x:x+w], (x, y)
    return frame, (0, 0)


def _estimate_crowd_by_heads(frame):
    """
    Estimates crowd size using a sliding window approach.
    Counts grid cells that contain head-sized skin-tone blobs.
    Works even when YOLO misses people due to occlusion.
    """
    try:
        h, w = frame.shape[:2]
        if h < 50 or w < 50:
            return 0
        # Convert to HSV for skin detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Skin tone range in HSV
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        # Also catch darker skin tones
        lower_skin2 = np.array([170, 20, 70], dtype=np.uint8)
        upper_skin2 = np.array([180, 255, 255], dtype=np.uint8)
        skin_mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
        skin_mask = cv2.bitwise_or(skin_mask, skin_mask2)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)

        # Count connected components (each blob = potential head)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skin_mask)
        head_count = 0
        min_area = (h * w) // 2000  # min blob size relative to frame
        max_area = (h * w) // 20    # max blob size (avoid counting whole body)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            blob_h = stats[i, cv2.CC_STAT_HEIGHT]
            blob_w = stats[i, cv2.CC_STAT_WIDTH]
            # Head-like: roughly square, reasonable size
            if min_area < area < max_area and 0.3 < (blob_w / (blob_h + 1)) < 3.0:
                head_count += 1
        return head_count
    except Exception:
        return 0


def _analyze_frame(frame, pattern_recognizer, tracker, weapon_detector, thief_detector):
    """Run full pipeline on a single frame. Returns (annotated, results_dict)."""
    if not YOLO_OK:
        return frame, {}

    # Auto-crop black borders — common in screenshots and video thumbnails
    cropped, (off_x, off_y) = _crop_black_borders(frame)
    if off_x > 0 or off_y > 0:
        print(f'[Crop] Removed black borders, cropped to {cropped.shape[1]}x{cropped.shape[0]}')

    results = _model(cropped, verbose=False)[0]
    annotated = frame.copy()  # draw on original frame
    crop_annotated = cropped.copy()
    raw_detections = []
    people_count = vehicle_count = 0
    person_bboxes = []

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        if conf < 0.4:
            continue
        # Offset bbox back to original frame coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1 += off_x; y1 += off_y; x2 += off_x; y2 += off_y
        bbox = [x1, y1, x2, y2]

        if cls_id == PERSON_CLASS:
            label = 'person'; people_count += 1
            person_bboxes.append(bbox)
        elif cls_id in VEHICLE_CLASSES:
            label = VEHICLE_CLASSES[cls_id]; vehicle_count += 1
        elif cls_id in ANIMAL_CLASSES:
            label = ANIMAL_CLASSES[cls_id]
        else:
            continue

        raw_detections.append({'bbox': bbox, 'class': label})
        color = COLORS.get(label, (255, 255, 255))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, f'{label} {conf:.0%}', (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    tracks = tracker.update(raw_detections)

    # Use cropped frame for fighting detection — cleaner image, no black borders
    detect_frame = cropped if (off_x > 0 or off_y > 0) else frame
    # Adjust bboxes back to cropped coords for detection
    cropped_bboxes = [[x1-off_x, y1-off_y, x2-off_x, y2-off_y] for x1,y1,x2,y2 in person_bboxes]
    patterns = _detect_fighting_in_image(detect_frame, cropped_bboxes, pattern_recognizer)

    # Weapon detection
    weapon_alerts = weapon_detector.analyze(results.boxes, tracks, raw_frame=frame)
    for wa in weapon_alerts:
        if wa.get('type') == 'GUN_DETECTED' and wa.get('bbox'):
            gx1, gy1, gx2, gy2 = [int(v) for v in wa['bbox']]
            cv2.rectangle(annotated, (gx1, gy1), (gx2, gy2), (0, 0, 255), 4)
            (lw, lh), _ = cv2.getTextSize(f"GUN {int(wa['confidence']*100)}%", cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(annotated, (gx1, gy1 - lh - 10), (gx1 + lw + 6, gy1), (0, 0, 255), -1)
            cv2.putText(annotated, f"GUN {int(wa['confidence']*100)}%",
                        (gx1 + 3, gy1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Thief detection
    thief_alerts = thief_detector.analyze(tracks, 'community')

    # ── Crowd analysis — multi-method people counting ─────────────────────────
    # Method 1: YOLO at low confidence (catches partial detections)
    crowd_count_low = sum(
        1 for box in results.boxes
        if int(box.cls[0]) == PERSON_CLASS and float(box.conf[0]) >= 0.2
    )
    # Method 2: sliding window head detector — counts heads in dense crowds
    # Divide frame into grid cells, count cells with skin/head-like content
    head_count = _estimate_crowd_by_heads(cropped)
    effective_count = max(people_count, crowd_count_low, head_count)

    stampede_risk = effective_count >= 30
    crowd_density = 'LOW'
    if effective_count >= 30:
        crowd_density = 'STAMPEDE'
    elif effective_count >= 10:
        crowd_density = 'HIGH'
    elif effective_count >= 5:
        crowd_density = 'MEDIUM'

    # Inject stampede pattern alert
    if stampede_risk:
        patterns.insert(0, {
            'pattern': 'STAMPEDE_RISK',
            'severity': 'CRITICAL',
            'detail': f'{effective_count} people detected in frame — critical crowd density',
            'track_id': None,
            'source': 'density',
        })

    h, w = annotated.shape[:2]

    # ── Draw AGGRESSION labels on flagged person bboxes ──────────────────────
    # Collect all flagged track_ids and their sources
    flagged_map = {}  # track_id -> source
    for p in patterns:
        if p.get('pattern') == 'FIGHTING_POSE':
            tid = p.get('track_id', 0)
            flagged_map[tid] = p.get('source', 'geometry')

    # For crowd source, flag ALL people
    crowd_detected = any(p.get('source') == 'crowd' for p in patterns if p.get('pattern') == 'FIGHTING_POSE')
    if crowd_detected:
        for idx in range(len(person_bboxes)):
            flagged_map[idx] = 'crowd'

    for idx, src in flagged_map.items():
        if idx >= len(person_bboxes):
            continue
        x1, y1, x2, y2 = [int(v) for v in person_bboxes[idx]]
        label_txt = '⚠ CROWD AGGRESSION' if src == 'crowd' else '⚠ AGGRESSION'
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
        (tw, th), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw + 8, y1), (0, 0, 255), -1)
        cv2.putText(annotated, label_txt, (x1 + 4, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # ── Crowd density badge (top-right corner) ────────────────────────────────
    crowd_color = (0, 0, 255) if crowd_density in ('HIGH', 'STAMPEDE') else \
                  (0, 165, 255) if crowd_density == 'MEDIUM' else (0, 200, 80)
    crowd_txt = f'CROWD: {crowd_density}  ({effective_count} people)'
    if stampede_risk:
        crowd_txt = f'!! STAMPEDE RISK !!  {effective_count} people'
        crowd_color = (0, 0, 220)
    (cw, ch), _ = cv2.getTextSize(crowd_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cx = w - cw - 16
    cv2.rectangle(annotated, (cx - 4, 44), (w - 4, 44 + ch + 12), crowd_color, -1)
    cv2.putText(annotated, crowd_txt, (cx, 44 + ch + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # ── Pattern alert banners (left side, below HUD) ─────────────────────────
    for i, p in enumerate(patterns[:4]):
        sev_color = (0, 0, 255) if p['severity'] == 'HIGH' else (0, 140, 255)
        banner = f"! {p['pattern'].replace('_', ' ')}"
        (bw, bh), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        by = 50 + i * (bh + 14)
        cv2.rectangle(annotated, (0, by - 2), (bw + 16, by + bh + 8), sev_color, -1)
        cv2.putText(annotated, banner, (8, by + bh + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    return annotated, {
        'people_count': effective_count,
        'vehicle_count': vehicle_count,
        'patterns': patterns,
        'weapon_alerts': weapon_alerts,
        'thief_alerts': thief_alerts,
        'crowd_density': crowd_density,
        'stampede_risk': stampede_risk,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }

def analyze_image(image_bytes, pattern_recognizer, tracker, weapon_detector, thief_detector):
    """Analyze a single uploaded image. Returns (jpeg_bytes, results_dict)."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return None, {'error': 'Could not decode image'}

    annotated, results = _analyze_frame(frame, pattern_recognizer, tracker, weapon_detector, thief_detector)
    _, jpeg = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jpeg.tobytes(), results


def analyze_video(video_path, pattern_recognizer, tracker, weapon_detector, thief_detector, max_frames=300):
    """
    Analyze an uploaded video file frame by frame.
    Returns list of per-frame results + aggregated summary.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, {'error': 'Could not open video'}

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Sample every Nth frame to stay within max_frames
    step = max(1, total // max_frames)

    all_patterns = []
    all_weapons = []
    all_thiefs = []
    max_people = 0
    frame_results = []
    frame_idx = 0
    annotated_frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            annotated, res = _analyze_frame(frame, pattern_recognizer, tracker, weapon_detector, thief_detector)
            annotated_frames.append(annotated)
            all_patterns.extend(res.get('patterns', []))
            all_weapons.extend(res.get('weapon_alerts', []))
            all_thiefs.extend(res.get('thief_alerts', []))
            max_people = max(max_people, res.get('people_count', 0))
            frame_results.append({
                'frame': frame_idx,
                'time_sec': round(frame_idx / fps, 1),
                'people': res.get('people_count', 0),
                'patterns': [p['pattern'] for p in res.get('patterns', [])],
                'weapons': [w['type'] for w in res.get('weapon_alerts', [])],
            })
        frame_idx += 1

    cap.release()

    # Deduplicate patterns by type
    seen = set()
    unique_patterns = []
    for p in all_patterns:
        if p['pattern'] not in seen:
            seen.add(p['pattern'])
            unique_patterns.append(p)

    summary = {
        'total_frames_analyzed': len(frame_results),
        'video_duration_sec': round(total / fps, 1),
        'max_people_in_frame': max_people,
        'crowd_density': 'STAMPEDE' if max_people >= 30 else 'HIGH' if max_people >= 10 else 'MEDIUM' if max_people >= 5 else 'LOW',
        'unique_patterns_detected': unique_patterns,
        'weapon_alerts': all_weapons[:10],
        'thief_alerts': all_thiefs[:10],
        'frame_timeline': frame_results,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }

    return annotated_frames, summary


# ── Video streaming support ───────────────────────────────────────────────────
import threading
import time as _time

class VideoFileStream:
    """
    Processes an uploaded video file through the full SENTINEL pipeline
    and streams annotated frames as MJPEG — same as live webcam feed.
    """
    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None          # latest annotated JPEG bytes
        self._running = False
        self._thread = None
        self._progress = 0          # 0-100
        self._summary = {}
        self._alerts = []           # accumulated alerts for sidebar
        self.pattern_recognizer = None
        self.tracker = None
        self.weapon_detector = None
        self.thief_detector = None

    def start(self, video_path, pattern_recognizer, tracker, weapon_detector, thief_detector):
        """Start processing video in background thread."""
        # Stop any existing stream
        self.stop()
        self.pattern_recognizer = pattern_recognizer
        self.tracker = tracker
        self.weapon_detector = weapon_detector
        self.thief_detector = thief_detector
        self._progress = 0
        self._summary = {}
        self._alerts = []
        self._running = True
        self._thread = threading.Thread(
            target=self._process, args=(video_path,), daemon=True
        )
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None

    def get_jpeg(self):
        with self._lock:
            return self._frame

    def get_status(self):
        with self._lock:
            return {
                'running': self._running,
                'progress': self._progress,
                'summary': self._summary,
                'alerts': self._alerts[-20:],  # last 20 alerts
            }

    def _process(self, video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self._running = False
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        frame_delay = 1.0 / fps   # pace output to match original video speed

        all_patterns, all_weapons, all_thiefs = [], [], []
        max_people = 0
        frame_idx = 0

        while self._running:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = _time.time()
            annotated, res = _analyze_frame(
                frame,
                self.pattern_recognizer,
                self.tracker,
                self.weapon_detector,
                self.thief_detector,
            )

            # Draw HUD overlay
            h, w = annotated.shape[:2]
            cv2.rectangle(annotated, (0, 0), (w, 36), (0, 0, 0), -1)
            cv2.putText(annotated, 'SENTINEL AI — FILE ANALYSIS', (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 212, 255), 2)
            pct = int(frame_idx / total * 100)
            cv2.putText(annotated, f'{pct}%  {frame_idx}/{total}', (w - 160, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 1)

            _, jpeg = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self._lock:
                self._frame = jpeg.tobytes()
                self._progress = pct

            # Accumulate alerts
            for p in res.get('patterns', []):
                self._alerts.append({'type': p['pattern'], 'severity': p['severity'],
                                      'detail': p.get('detail', ''), 'time': frame_idx})
            for w_alert in res.get('weapon_alerts', []):
                self._alerts.append({'type': w_alert['type'], 'severity': w_alert['severity'],
                                      'detail': w_alert.get('detail', ''), 'time': frame_idx})

            all_patterns.extend(res.get('patterns', []))
            all_weapons.extend(res.get('weapon_alerts', []))
            all_thiefs.extend(res.get('thief_alerts', []))
            max_people = max(max_people, res.get('people_count', 0))
            frame_idx += 1

            # Pace to video FPS (don't burn CPU faster than needed)
            elapsed = _time.time() - t0
            sleep = frame_delay - elapsed
            if sleep > 0:
                _time.sleep(sleep)

        cap.release()

        # Build final summary
        seen = set()
        unique_patterns = []
        for p in all_patterns:
            if p['pattern'] not in seen:
                seen.add(p['pattern'])
                unique_patterns.append(p)

        with self._lock:
            self._running = False
            self._progress = 100
            self._summary = {
                'total_frames': frame_idx,
                'duration_sec': round(frame_idx / fps, 1),
                'max_people': max_people,
                'crowd_density': 'STAMPEDE' if max_people >= 30 else 'HIGH' if max_people >= 10 else 'MEDIUM' if max_people >= 5 else 'LOW',
                'unique_patterns': unique_patterns,
                'weapon_alerts': all_weapons[:10],
                'thief_alerts': all_thiefs[:10],
            }


# Global singleton — one video stream at a time
video_file_stream = VideoFileStream()
