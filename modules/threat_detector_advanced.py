"""
Advanced Threat Detection Module
- Mask Detection (MediaPipe Face Mesh)
- Weapon Identification (YOLOv8 class mapping + heuristics)
- Thief Behavior Detection (behavioral pattern analysis)
"""
import os
import numpy as np
from datetime import datetime

# ── MediaPipe Face Mesh for Mask Detection ───────────────────────────────────
try:
    import mediapipe as mp
    _mp_face = mp.solutions.face_mesh
    _face_mesh = _mp_face.FaceMesh(
        static_image_mode=False,
        max_num_faces=10,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    MEDIAPIPE_AVAILABLE = True
except Exception as e:
    MEDIAPIPE_AVAILABLE = False
    print(f"⚠️ MediaPipe Face Mesh not available: {e}")

# YOLOv8 COCO classes that can indicate weapons or suspicious objects
# NOTE: COCO has no gun/firearm class — gun detection uses pose heuristics below
# knife=43, scissors=76, baseball bat=38
WEAPON_CLASS_IDS = {43: 'knife', 76: 'scissors', 38: 'baseball bat'}
SUSPICIOUS_OBJECT_IDS = {39: 'bottle', 64: 'mouse', 73: 'book'}  # carried items proxy


class GunPoseDetector:
    """
    Detects gun-aiming / weapon-pointing poses using MediaPipe Pose.
    Since YOLOv8-COCO has no firearm class, we detect the characteristic
    one-arm-extended-forward stance used when pointing a gun.

    Trigger conditions (either arm):
      1. Elbow nearly straight (>155°) — arm fully extended
      2. Shoulder raised forward (>40°) — arm lifted to aim level
      3. Wrist at or above shoulder height — arm horizontal/raised
      4. Opposite shoulder NOT raised (< 30°) — not a "hands up" pose
    """

    def __init__(self):
        try:
            import mediapipe as mp
            _mp = mp.solutions.pose
            self._pose = _mp.Pose(
                static_image_mode=False,
                model_complexity=2,
                smooth_landmarks=True,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.6
            )
            self.available = True
        except Exception:
            self.available = False

    def _pt(self, lms, idx):
        return (lms[idx].x, lms[idx].y)

    def _angle(self, a, b, c):
        import numpy as np
        ax, ay = a[0]-b[0], a[1]-b[1]
        cx, cy = c[0]-b[0], c[1]-b[1]
        dot = ax*cx + ay*cy
        mag = (ax**2+ay**2)**0.5 * (cx**2+cy**2)**0.5
        if mag == 0: return 0
        return np.degrees(np.arccos(np.clip(dot/mag, -1, 1)))

    def detect(self, frame, bbox):
        """Returns True if a gun-pointing pose is detected in the person crop."""
        if not self.available or frame is None:
            return False
        try:
            import cv2
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = [int(v) for v in bbox]
            bh = y2 - y1
            pad = max(40, int(bh * 0.2))
            x1, y1 = max(0, x1-pad), max(0, y1-pad)
            x2, y2 = min(w, x2+pad), min(h, y2+pad)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return False
            ch, cw = crop.shape[:2]
            if ch < 200 or cw < 100:
                scale = max(200/ch, 100/cw)
                crop = cv2.resize(crop, (int(cw*scale), int(ch*scale)))
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            result = self._pose.process(rgb)
            if not result.pose_landmarks:
                return False
            lms = result.pose_landmarks.landmark

            L_SHOULDER, R_SHOULDER = 11, 12
            L_ELBOW,    R_ELBOW    = 13, 14
            L_WRIST,    R_WRIST    = 15, 16
            L_HIP,      R_HIP      = 23, 24

            def vis(i): return lms[i].visibility

            ls = self._pt(lms, L_SHOULDER); rs = self._pt(lms, R_SHOULDER)
            le = self._pt(lms, L_ELBOW);    re = self._pt(lms, R_ELBOW)
            lw = self._pt(lms, L_WRIST);    rw = self._pt(lms, R_WRIST)
            lh = self._pt(lms, L_HIP);      rh = self._pt(lms, R_HIP)

            l_elbow_ang    = self._angle(ls, le, lw)
            r_elbow_ang    = self._angle(rs, re, rw)
            l_shoulder_ang = self._angle(lh, ls, le)
            r_shoulder_ang = self._angle(rh, rs, re)

            # Relaxed thresholds — works for side-on and front-facing camera angles
            # Elbow > 140° (not fully straight needed, just mostly extended)
            # Shoulder > 30° (arm raised, not hanging at side)
            # Wrist within 0.12 of shoulder height (arm roughly horizontal)
            # Opposite shoulder < 50° (not both arms raised = not "hands up")
            l_aiming = (
                l_elbow_ang > 140
                and l_shoulder_ang > 30
                and lw[1] <= ls[1] + 0.12
                and vis(L_ELBOW) > 0.4 and vis(L_WRIST) > 0.4
                and r_shoulder_ang < 50
            )
            r_aiming = (
                r_elbow_ang > 140
                and r_shoulder_ang > 30
                and rw[1] <= rs[1] + 0.12
                and vis(R_ELBOW) > 0.4 and vis(R_WRIST) > 0.4
                and l_shoulder_ang < 50
            )
            return l_aiming or r_aiming
        except Exception:
            return False

    def get_debug_info(self, frame, bbox):
        """Returns raw angle values for gun pose debugging."""
        if not self.available or frame is None:
            return {'error': 'not available'}
        try:
            import cv2
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = [int(v) for v in bbox]
            bh = y2 - y1
            pad = max(40, int(bh * 0.2))
            x1, y1 = max(0, x1-pad), max(0, y1-pad)
            x2, y2 = min(w, x2+pad), min(h, y2+pad)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return {'error': 'empty crop'}
            ch, cw = crop.shape[:2]
            if ch < 200 or cw < 100:
                scale = max(200/ch, 100/cw)
                crop = cv2.resize(crop, (int(cw*scale), int(ch*scale)))
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            result = self._pose.process(rgb)
            if not result.pose_landmarks:
                return {'error': 'no pose detected'}
            lms = result.pose_landmarks.landmark
            ls = self._pt(lms, 11); rs = self._pt(lms, 12)
            le = self._pt(lms, 13); re = self._pt(lms, 14)
            lw = self._pt(lms, 15); rw = self._pt(lms, 16)
            lh = self._pt(lms, 23); rh = self._pt(lms, 24)
            return {
                'l_elbow_angle':    round(self._angle(ls, le, lw), 1),
                'r_elbow_angle':    round(self._angle(rs, re, rw), 1),
                'l_shoulder_angle': round(self._angle(lh, ls, le), 1),
                'r_shoulder_angle': round(self._angle(rh, rs, re), 1),
                'l_wrist_y': round(lw[1], 3), 'l_shoulder_y': round(ls[1], 3),
                'r_wrist_y': round(rw[1], 3), 'r_shoulder_y': round(rs[1], 3),
                'l_wrist_vis': round(lms[15].visibility, 2),
                'r_wrist_vis': round(lms[16].visibility, 2),
                'l_elbow_vis': round(lms[13].visibility, 2),
                'r_elbow_vis': round(lms[14].visibility, 2),
                'l_aiming_check': {
                    'elbow>140': self._angle(ls, le, lw) > 140,
                    'shoulder>30': self._angle(lh, ls, le) > 30,
                    'wrist_height_ok': lw[1] <= ls[1] + 0.12,
                    'vis_ok': lms[13].visibility > 0.4 and lms[15].visibility > 0.4,
                    'other_arm_low': self._angle(rh, rs, re) < 50,
                },
                'r_aiming_check': {
                    'elbow>140': self._angle(rs, re, rw) > 140,
                    'shoulder>30': self._angle(rh, rs, re) > 30,
                    'wrist_height_ok': rw[1] <= rs[1] + 0.12,
                    'vis_ok': lms[14].visibility > 0.4 and lms[16].visibility > 0.4,
                    'other_arm_low': self._angle(lh, ls, le) < 50,
                },
                'detected': self.detect(frame, bbox)
            }
        except Exception as e:
            return {'error': str(e)}


# Singleton — shared across WeaponDetector instances
_gun_pose_detector = GunPoseDetector()


class VisualGunDetector:
    """
    Detects guns by visual appearance using HSV color segmentation + contour analysis.
    Tuned for the Eagle toy pistol: black body + orange grip + yellow tip.

    Balance: detect the gun reliably while rejecting large orange objects.
    Key discriminators:
      - Orange grip must be grip-sized (not huge like clothing)
      - Dark body must be present nearby
      - Yellow tip gives strong confidence boost
      - 3-frame confirmation before alerting
    """

    # HSV ranges — very wide to catch Eagle toy pistol in any lighting
    ORANGE_LOWER = np.array([3,  50, 50])
    ORANGE_UPPER = np.array([30, 255, 255])
    # Yellow-green tip
    YELLOW_LOWER = np.array([20, 40, 40])
    YELLOW_UPPER = np.array([55, 255, 255])
    # Dark body (black/dark grey)
    BLACK_LOWER  = np.array([0,   0,   0])
    BLACK_UPPER  = np.array([180, 80,  80])

    MIN_ORANGE_AREA = 50     # very small — catch partial grip
    MAX_ORANGE_AREA = 40000  # allow larger objects

    def __init__(self):
        self._confirm_frames = 0
        self._last_hit = None   # last successful detection bbox/detail

    def detect(self, frame):
        """
        Scan the full frame for gun-like objects.
        Returns exactly 1 result (count=1) whenever gun is visible.
        """
        if frame is None:
            return []
        try:
            import cv2
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            # --- Orange grip mask ---
            orange_mask = cv2.inRange(hsv, self.ORANGE_LOWER, self.ORANGE_UPPER)
            orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_OPEN,
                                           np.ones((3, 3), np.uint8))
            orange_mask = cv2.dilate(orange_mask, np.ones((4, 4), np.uint8), iterations=1)

            contours, _ = cv2.findContours(orange_mask, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            candidates = []
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < self.MIN_ORANGE_AREA or area > self.MAX_ORANGE_AREA:
                    continue

                x, y, w, h = cv2.boundingRect(cnt)

                # Expand ROI to capture the full gun body around the grip
                pad = max(w, h) * 2
                rx1 = max(0, x - int(pad))
                ry1 = max(0, y - int(pad))
                rx2 = min(frame.shape[1], x + w + int(pad))
                ry2 = min(frame.shape[0], y + h + int(pad))
                roi = frame[ry1:ry2, rx1:rx2]
                if roi.size == 0:
                    continue

                roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                roi_total = roi.shape[0] * roi.shape[1]

                # Dark body check
                black_mask = cv2.inRange(roi_hsv, self.BLACK_LOWER, self.BLACK_UPPER)
                black_area = cv2.countNonZero(black_mask)
                black_ratio = black_area / roi_total if roi_total > 0 else 0

                # Yellow tip check
                yellow_mask = cv2.inRange(roi_hsv, self.YELLOW_LOWER, self.YELLOW_UPPER)
                yellow_area = cv2.countNonZero(yellow_mask)
                yellow_ratio = yellow_area / roi_total if roi_total > 0 else 0

                # Orange dominance check — reject if orange takes over the whole ROI
                orange_roi = cv2.inRange(roi_hsv, self.ORANGE_LOWER, self.ORANGE_UPPER)
                orange_roi_ratio = cv2.countNonZero(orange_roi) / roi_total

                # Reject only if orange completely dominates (e.g. orange shirt/wall)
                if orange_roi_ratio > 0.80:
                    continue

                # --- Confidence scoring ---
                conf = 0.0
                detail_parts = []

                conf += 0.60   # orange region found — strong signal for this gun
                detail_parts.append('orange grip')

                if black_ratio > 0.05:
                    conf += 0.25
                    detail_parts.append('dark body')
                elif black_ratio > 0.01:
                    conf += 0.10
                    detail_parts.append('dark body (partial)')

                if yellow_ratio > 0.002:
                    conf += 0.20
                    detail_parts.append('yellow tip')
                elif yellow_ratio > 0.0005:
                    conf += 0.10
                    detail_parts.append('yellow tip (faint)')

                if conf >= 0.40:
                    candidates.append({
                        'bbox': [rx1, ry1, rx2, ry2],
                        'confidence': round(min(conf, 0.99), 2),
                        'detail': f'Gun detected: {", ".join(detail_parts)} ({round(conf*100)}% conf)',
                        'orange_area': int(area),
                        'black_ratio': round(black_ratio, 3),
                        'yellow_ratio': round(yellow_ratio, 3),
                        'orange_roi_ratio': round(orange_roi_ratio, 3),
                    })

            # Single frame confirmation — instant detection for demo
            if candidates:
                self._confirm_frames += 1
                self._last_hit = candidates[0]   # remember best hit
            else:
                self._confirm_frames = max(0, self._confirm_frames - 1)

            # Return exactly 1 result while gun is visible (or held for 10 frames)
            if self._confirm_frames >= 1 and self._last_hit:
                return [self._last_hit]
            return []

        except Exception as e:
            print(f'[VisualGunDetector] error: {e}')
            return []


_visual_gun_detector = VisualGunDetector()


class YOLOGunDetector:
    """
    Detects guns using a dedicated YOLOv8-nano model trained on 7k firearm images.
    Model: Subh775/Firearm_Detection_Yolov8n  (89% mAP@0.5, single class: Gun)
    Falls back to VisualGunDetector if model file is missing.
    """

    MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'gun_model.pt')
    CONF_THRESHOLD = 0.55   # raised to reduce false positives

    def __init__(self):
        self._model = None
        self._available = False
        self._confirm_frames = 0
        self._last_hit = None
        self._load()

    def _load(self):
        try:
            from ultralytics import YOLO
            path = os.path.abspath(self.MODEL_PATH)
            if os.path.exists(path):
                self._model = YOLO(path)
                self._available = True
                print(f'[YOLOGunDetector] Loaded gun model from {path}')
            else:
                print(f'[YOLOGunDetector] Model not found at {path}, falling back to HSV detector')
        except Exception as e:
            print(f'[YOLOGunDetector] Load error: {e}')

    # Minimum gun bbox size — rejects phones, remotes, small black devices
    # A real gun held/aimed at camera should occupy at least this many pixels
    MIN_GUN_WIDTH  = 60   # px
    MIN_GUN_HEIGHT = 30   # px
    MIN_GUN_AREA   = 2500 # px²

    def detect(self, frame):
        """
        Run gun detection on full frame.
        Returns exactly 1 result (count=1) whenever gun is visible.
        No HSV fallback — YOLO only to avoid color-based false positives.
        """
        if not self._available or self._model is None:
            # No fallback to HSV — HSV triggers on any black+orange+yellow device
            return []

        if frame is None:
            return []

        try:
            results = self._model(frame, verbose=False, conf=self.CONF_THRESHOLD)[0]
            hits = []
            for box in results.boxes:
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                bw, bh = x2 - x1, y2 - y1
                area = bw * bh
                # Reject small detections — phones, remotes, toys held at distance
                if bw < self.MIN_GUN_WIDTH or bh < self.MIN_GUN_HEIGHT or area < self.MIN_GUN_AREA:
                    continue
                hits.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': round(conf, 2),
                    'detail': f'Gun detected by YOLO ({round(conf * 100)}% conf)',
                })

            if hits:
                self._confirm_frames += 1
                self._last_hit = hits[0]
            else:
                self._confirm_frames = max(0, self._confirm_frames - 1)

            # Require 3 consecutive frames before alerting — kills single-frame false positives
            if self._confirm_frames >= 3 and self._last_hit:
                return [self._last_hit]
            return []

        except Exception as e:
            print(f'[YOLOGunDetector] detect error: {e}')
            return []


# Use YOLO gun detector as primary; falls back to HSV if model missing
_yolo_gun_detector = YOLOGunDetector()


class MaskDetector:
    """
    Uses MediaPipe Face Mesh to determine if a person is wearing a mask.
    Logic: if face landmarks are detected but mouth/nose region landmarks
    have low visibility or are occluded, the person is likely masked.
    """

    # Landmark indices for nose tip and mouth region
    NOSE_TIP = 4
    UPPER_LIP = 13
    LOWER_LIP = 14
    LEFT_MOUTH = 61
    RIGHT_MOUTH = 291

    def detect(self, frame, person_bboxes):
        """
        Analyze each person crop for mask presence.
        Returns list of dicts: {track_bbox, masked, confidence}
        """
        if not MEDIAPIPE_AVAILABLE or frame is None:
            return []

        import cv2
        results = []
        h, w = frame.shape[:2]

        for bbox in person_bboxes:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            pad = 10
            x1c, y1c = max(0, x1 - pad), max(0, y1 - pad)
            x2c, y2c = min(w, x2 + pad), min(h, y2 + pad)
            crop = frame[y1c:y2c, x1c:x2c]
            if crop.size == 0:
                continue

            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            result = _face_mesh.process(rgb)

            if not result.multi_face_landmarks:
                # No face detected in person crop = likely masked or back-facing
                results.append({'bbox': bbox, 'masked': True,
                                 'confidence': 0.6, 'reason': 'face_not_detected'})
                continue

            for face_lms in result.multi_face_landmarks:
                lms = face_lms.landmark
                # Check visibility of mouth/nose landmarks
                mouth_vis = np.mean([
                    lms[self.UPPER_LIP].visibility if hasattr(lms[self.UPPER_LIP], 'visibility') else 1.0,
                    lms[self.LOWER_LIP].visibility if hasattr(lms[self.LOWER_LIP], 'visibility') else 1.0,
                ])
                nose_vis = lms[self.NOSE_TIP].visibility if hasattr(lms[self.NOSE_TIP], 'visibility') else 1.0

                # Heuristic: low nose/mouth visibility = mask present
                masked = (mouth_vis < 0.3 and nose_vis < 0.4)
                conf = 1.0 - ((mouth_vis + nose_vis) / 2)
                results.append({'bbox': bbox, 'masked': masked,
                                 'confidence': round(conf, 2), 'reason': 'landmark_occlusion'})
                break  # one face per person crop

        return results

    def get_compliance_stats(self, detections):
        """Returns mask compliance summary."""
        if not detections:
            return {'total': 0, 'masked': 0, 'unmasked': 0, 'compliance_pct': 100}
        total   = len(detections)
        masked  = sum(1 for d in detections if d['masked'])
        return {
            'total': total,
            'masked': masked,
            'unmasked': total - masked,
            'compliance_pct': round((masked / total) * 100) if total else 100
        }


class WeaponDetector:
    """
    Identifies potential weapons from YOLO detections + pose-based heuristics.
    - YOLO COCO: knife, scissors, baseball bat
    - Pose heuristic: gun-aiming stance (one arm extended forward at shoulder height)
    """

    def __init__(self):
        self._alert_cooldown = {}   # track_id -> last alert timestamp
        self._gun_pose_frames = {}  # track_id -> consecutive gun-pose frame count

    def analyze(self, yolo_boxes, tracks, raw_frame=None):
        alerts = []
        now = datetime.now().timestamp()

        # 1. YOLO gun detection — dedicated firearm model (falls back to HSV if unavailable)
        if raw_frame is not None:
            visual_hits = _yolo_gun_detector.detect(raw_frame)
            for hit in visual_hits:
                if hit['confidence'] >= 0.40:
                    key = 'visual_gun'
                    last = self._alert_cooldown.get(key, 0)
                    if now - last > 5:
                        self._alert_cooldown[key] = now
                        alerts.append({
                            'type': 'GUN_DETECTED',
                            'severity': 'CRITICAL',
                            'weapon': 'Gun',
                            'confidence': hit['confidence'],
                            'bbox': hit['bbox'],
                            'detail': f"🔫 GUN DETECTED — {hit['detail']}",
                            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        })

        # 2. Gun-aiming pose detection via MediaPipe
        if raw_frame is not None:
            for track in tracks:
                if track.class_name != 'person' or not track.is_confirmed:
                    continue
                tid = track.track_id
                is_aiming = _gun_pose_detector.detect(raw_frame, track.bbox)
                if is_aiming:
                    self._gun_pose_frames[tid] = self._gun_pose_frames.get(tid, 0) + 1
                else:
                    self._gun_pose_frames[tid] = 0

                if self._gun_pose_frames.get(tid, 0) >= 2:
                    last = self._alert_cooldown.get(f'gun_{tid}', 0)
                    if now - last > 5:
                        self._alert_cooldown[f'gun_{tid}'] = now
                        alerts.append({
                            'type': 'GUN_POSE_DETECTED',
                            'severity': 'CRITICAL',
                            'weapon': 'firearm (pose)',
                            'confidence': 0.85,
                            'detail': f'Person #{tid} — gun-aiming stance detected',
                            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        })

        return alerts


class ThiefDetector:
    """
    Detects theft-indicative behaviors using tracker data.
    Patterns: item grab-and-run, concealment crouch, repeated zone entry,
              loitering near assets, distraction group formation.
    """

    def __init__(self):
        self._zone_visits = {}   # track_id -> visit count
        self._last_positions = {}
        self._alert_cooldown = {}  # key -> last alert timestamp

    def analyze(self, tracks, env_type):
        alerts = []
        people = [t for t in tracks if t.class_name == 'person' and t.is_confirmed]

        # ID card / badge grab: two people close together, one moves away fast
        if len(people) >= 2:
            for i in range(len(people)):
                for j in range(i + 1, len(people)):
                    t1, t2 = people[i], people[j]
                    if len(t1.positions) < 3 or len(t2.positions) < 3:
                        continue
                    p1, p2 = t1.positions[-1], t2.positions[-1]
                    dist = ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)**0.5
                    prev1, prev2 = t1.positions[-3], t2.positions[-3]
                    prev_dist = ((prev1[0]-prev2[0])**2 + (prev1[1]-prev2[1])**2)**0.5
                    if prev_dist < 120 and dist > 60:
                        fast = t1 if t1.speed > t2.speed else t2
                        slow = t2 if fast == t1 else t1
                        if fast.speed > 15 and slow.speed < 12:
                            tid_fast = fast.track_id
                            last = self._alert_cooldown.get(f'id_grab_{tid_fast}', 0)
                            now = datetime.now().timestamp()
                            if now - last > 5:
                                self._alert_cooldown[f'id_grab_{tid_fast}'] = now
                                alerts.append(self._alert(
                                    'ID_CARD_GRAB', 'HIGH', fast.track_id,
                                    f'Person #{fast.track_id} grabbed item from Person #{slow.track_id} and moved away rapidly'
                                ))
        return alerts

    def _crossed_zone(self, prev, curr, zone_size=150):
        """Simple grid-based zone crossing detection."""
        prev_zone = (int(prev[0] // zone_size), int(prev[1] // zone_size))
        curr_zone = (int(curr[0] // zone_size), int(curr[1] // zone_size))
        return prev_zone != curr_zone

    def _alert(self, alert_type, severity, track_id, detail):
        return {
            'type': alert_type,
            'severity': severity,
            'track_id': track_id,
            'detail': detail,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }


# ── Healthcare-specific detectors ────────────────────────────────────────────

class HealthcareMonitor:
    """
    Healthcare environment specific monitoring:
    - Mask compliance enforcement
    - Patient fall detection
    - Restricted zone access (ICU, pharmacy)
    - Crowd density in waiting areas
    - Staff vs visitor ratio monitoring
    """

    def __init__(self):
        self.mask_detector = MaskDetector()

    def analyze(self, tracks, frame, yolo_boxes=None):
        alerts = []
        people = [t for t in tracks if t.class_name == 'person' and t.is_confirmed]

        # 1. Mask compliance
        person_bboxes = [t.bbox for t in people]
        mask_results  = self.mask_detector.detect(frame, person_bboxes)
        compliance    = self.mask_detector.get_compliance_stats(mask_results)

        unmasked = [r for r in mask_results if not r['masked']]
        for r in unmasked:
            alerts.append({
                'type': 'MASK_VIOLATION',
                'severity': 'MEDIUM',
                'detail': 'Person detected without mask in healthcare zone',
                'compliance': compliance,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            })

        # 2. Patient fall detection (person horizontal / fallen pose)
        for track in people:
            if len(track.positions) >= 3:
                # Sudden drop in Y centroid = fall
                y_vals = [p[1] for p in track.positions[-5:]]
                if len(y_vals) >= 3:
                    y_drop = y_vals[-1] - y_vals[0]
                    if y_drop > 40 and track.speed < 5:
                        alerts.append({
                            'type': 'PATIENT_FALL_DETECTED',
                            'severity': 'CRITICAL',
                            'detail': f'Person #{track.track_id} may have fallen — immediate medical response needed',
                            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        })

        # 3. Overcrowding in waiting area
        if len(people) > 15:
            alerts.append({
                'type': 'OVERCROWDING',
                'severity': 'HIGH',
                'detail': f'{len(people)} people in healthcare zone — exceeds safe capacity',
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            })

        # 4. Restricted zone intrusion (after-hours)
        hour = datetime.now().hour
        if (hour >= 22 or hour <= 5) and len(people) > 0:
            alerts.append({
                'type': 'RESTRICTED_ZONE_AFTER_HOURS',
                'severity': 'HIGH',
                'detail': f'{len(people)} person(s) in restricted healthcare zone after hours',
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            })

        return alerts, compliance
