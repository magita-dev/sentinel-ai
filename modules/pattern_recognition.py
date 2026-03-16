import cv2
import numpy as np
from datetime import datetime

try:
    import mediapipe as mp
    _mp_pose = mp.solutions.pose
    _pose = _mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        smooth_segmentation=False,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3
    )
    _pose_static = _mp_pose.Pose(
        static_image_mode=True,
        model_complexity=2,
        smooth_landmarks=False,
        enable_segmentation=False,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3
    )
    MEDIAPIPE_AVAILABLE = True
    print("MediaPipe Pose loaded")
except Exception as e:
    MEDIAPIPE_AVAILABLE = False
    _pose_static = None
    print(f"MediaPipe not available: {e}")

class KP:
    NOSE          = 0
    LEFT_SHOULDER = 11; RIGHT_SHOULDER = 12
    LEFT_ELBOW    = 13; RIGHT_ELBOW    = 14
    LEFT_WRIST    = 15; RIGHT_WRIST    = 16
    LEFT_HIP      = 23; RIGHT_HIP      = 24
    LEFT_KNEE     = 25; RIGHT_KNEE     = 26
    LEFT_ANKLE    = 27; RIGHT_ANKLE    = 28

def _lm(landmarks, idx):
    lm = landmarks[idx]
    return lm.x, lm.y, lm.visibility

def _angle(a, b, c):
    ax, ay = a[0] - b[0], a[1] - b[1]
    cx, cy = c[0] - b[0], c[1] - b[1]
    dot = ax * cx + ay * cy
    mag = (ax**2 + ay**2)**0.5 * (cx**2 + cy**2)**0.5
    if mag == 0:
        return 0
    return np.degrees(np.arccos(np.clip(dot / mag, -1, 1)))

def _pt(lms, idx):
    return (lms[idx].x, lms[idx].y)

def detect_palm_sos(frame):
    """
    SOS via open palm detection using skin-color HSV blob analysis.
    Fires when a large open-palm-sized skin blob is detected in the upper
    half of the frame (hand raised toward camera).
    No MediaPipe Hands needed - pure OpenCV, no crashes.
    """
    try:
        h, w = frame.shape[:2]
        # Only look at upper half of frame (raised hand area)
        upper = frame[:h//2, :]
        hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)

        # Skin tone range (covers most skin tones)
        lower1 = np.array([0,  20, 70],  dtype=np.uint8)
        upper1 = np.array([20, 255, 255], dtype=np.uint8)
        lower2 = np.array([170, 20, 70],  dtype=np.uint8)
        upper2 = np.array([180, 255, 255], dtype=np.uint8)
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, lower1, upper1),
            cv2.inRange(hsv, lower2, upper2)
        )

        # Morphological cleanup
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False

        # Largest skin blob
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        frame_area = h * w

        # Palm = skin blob that is:
        # - Large enough (at least 1.5% of frame area) = open palm close to camera
        # - Not too large (< 25% of frame) = not the whole body
        # - Roughly square aspect ratio (palm shape)
        min_area = frame_area * 0.015
        max_area = frame_area * 0.25

        if not (min_area < area < max_area):
            return False

        x, y, bw, bh = cv2.boundingRect(largest)
        aspect = bw / (bh + 1)

        # Palm is roughly square (0.5 to 2.0 aspect ratio)
        if not (0.4 < aspect < 2.2):
            return False

        # Convexity check: open palm has high convexity ratio
        hull = cv2.convexHull(largest)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            return False
        convexity = area / hull_area

        # Open palm: convexity > 0.6 (fingers spread = slightly lower)
        if convexity < 0.5:
            return False

        print(f'[SOS-Palm] area={int(area)} aspect={aspect:.2f} convexity={convexity:.2f} -> PALM DETECTED')
        return True

    except Exception as e:
        print(f'[SOS-Palm] error: {e}')
        return False


class PoseClassifier:
    def classify(self, frame, bbox):
        if MEDIAPIPE_AVAILABLE:
            result = self._classify_mediapipe(frame, bbox)
            if result:
                return result
        return self._classify_bbox_geometry(frame, bbox)

    def _classify_mediapipe(self, frame, bbox):
        if frame is None:
            return None
        try:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = [int(v) for v in bbox]
            bh = y2 - y1
            pad_x = max(40, int(bh * 0.15))
            pad_y = max(40, int(bh * 0.15))
            x1c, y1c = max(0, x1 - pad_x), max(0, y1 - pad_y)
            x2c, y2c = min(w, x2 + pad_x), min(h, y2 + pad_y)
            crop = frame[y1c:y2c, x1c:x2c]
            if crop.size == 0 or crop.shape[0] < 50 or crop.shape[1] < 30:
                return None
            ch, cw = crop.shape[:2]
            if ch < 200 or cw < 100:
                scale = max(200 / ch, 100 / cw)
                crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            result = _pose.process(rgb)
            if not result.pose_landmarks:
                return None
            return self._classify_landmarks(result.pose_landmarks.landmark)
        except Exception:
            return None

    def _classify_bbox_geometry(self, frame, bbox):
        if frame is None:
            return None
        try:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            bw = x2 - x1
            bh = y2 - y1
            if bh < 20 or bw < 10:
                return None
            aspect = bw / bh
            upper_y2 = y1 + int(bh * 0.5)
            h_frame, w_frame = frame.shape[:2]
            upper_crop = frame[max(0,y1):min(h_frame,upper_y2), max(0,x1):min(w_frame,x2)]
            if upper_crop.size == 0:
                return None
            gray = cv2.cvtColor(upper_crop, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.count_nonzero(edges) / (edges.shape[0] * edges.shape[1] + 1)
            if aspect > 0.75:
                return 'FIGHTING_POSE'
            if aspect > 0.58 and edge_density > 0.08:
                return 'FIGHTING_POSE'
        except Exception:
            pass
        return None

    def _classify_landmarks(self, lms):
        try:
            nose       = _pt(lms, KP.NOSE)
            l_shoulder = _pt(lms, KP.LEFT_SHOULDER)
            r_shoulder = _pt(lms, KP.RIGHT_SHOULDER)
            l_elbow    = _pt(lms, KP.LEFT_ELBOW)
            r_elbow    = _pt(lms, KP.RIGHT_ELBOW)
            l_wrist    = _pt(lms, KP.LEFT_WRIST)
            r_wrist    = _pt(lms, KP.RIGHT_WRIST)
            l_hip      = _pt(lms, KP.LEFT_HIP)
            r_hip      = _pt(lms, KP.RIGHT_HIP)

            def vis(idx):
                return lms[idx].visibility

            shoulder_mid_y = (l_shoulder[1] + r_shoulder[1]) / 2
            shoulder_mid_x = (l_shoulder[0] + r_shoulder[0]) / 2

            l_elbow_angle    = _angle(l_shoulder, l_elbow, l_wrist)
            r_elbow_angle    = _angle(r_shoulder, r_elbow, r_wrist)
            l_shoulder_angle = _angle(l_hip, l_shoulder, l_elbow)
            r_shoulder_angle = _angle(r_hip, r_shoulder, r_elbow)

            l_wrist_raised = l_wrist[1] < l_shoulder[1] and vis(KP.LEFT_WRIST) > 0.2
            r_wrist_raised = r_wrist[1] < r_shoulder[1] and vis(KP.RIGHT_WRIST) > 0.2
            l_wrist_head   = l_wrist[1] < nose[1] + 0.05 and vis(KP.LEFT_WRIST) > 0.2
            r_wrist_head   = r_wrist[1] < nose[1] + 0.05 and vis(KP.RIGHT_WRIST) > 0.2
            l_elbow_raised = l_elbow[1] < shoulder_mid_y + 0.05 and vis(KP.LEFT_ELBOW) > 0.2
            r_elbow_raised = r_elbow[1] < shoulder_mid_y + 0.05 and vis(KP.RIGHT_ELBOW) > 0.2
            l_jab          = l_elbow_angle > 120 and l_shoulder_angle > 20 and vis(KP.LEFT_ELBOW) > 0.2
            r_jab          = r_elbow_angle > 120 and r_shoulder_angle > 20 and vis(KP.RIGHT_ELBOW) > 0.2
            l_cocked       = l_elbow_angle < 110 and l_shoulder_angle > 30 and vis(KP.LEFT_ELBOW) > 0.2
            r_cocked       = r_elbow_angle < 110 and r_shoulder_angle > 30 and vis(KP.RIGHT_ELBOW) > 0.2
            forward_lean   = abs(nose[0] - shoulder_mid_x) > 0.08
            shoulder_width = abs(l_shoulder[0] - r_shoulder[0])
            elbow_spread   = abs(l_elbow[0] - r_elbow[0])
            wide_stance    = elbow_spread > shoulder_width * 1.3 and vis(KP.LEFT_ELBOW) > 0.2 and vis(KP.RIGHT_ELBOW) > 0.2
            both_elbows_up = l_elbow_raised and r_elbow_raised

            signals = [l_wrist_raised, r_wrist_raised, l_wrist_head, r_wrist_head,
                       l_elbow_raised, r_elbow_raised, l_jab, r_jab,
                       l_cocked, r_cocked, forward_lean, wide_stance, both_elbows_up]
            score = sum(1 for s in signals if s)

            if l_wrist_head or r_wrist_head or both_elbows_up:
                return 'FIGHTING_POSE'
            if score >= 2:
                return 'FIGHTING_POSE'

            hip_mid_y = (l_hip[1] + r_hip[1]) / 2
            if nose[1] > hip_mid_y - 0.1 and vis(KP.NOSE) > 0.3:
                return 'PERSON_FALLEN'

        except Exception:
            pass
        return None


class PatternRecognizer:
    POSE_SEVERITY = {
        'FIGHTING_POSE': ('HIGH',     'Fighting/striking pose detected'),
        'SOS_GESTURE':   ('CRITICAL', 'SOS palm gesture — person may be in danger'),
        'PERSON_FALLEN': ('CRITICAL', 'Person appears to have fallen'),
    }
    CONFIRM_FRAMES = {'FIGHTING_POSE': 1, 'SOS_GESTURE': 2, 'PERSON_FALLEN': 3}
    COOLDOWN       = {'FIGHTING_POSE': 1.5, 'SOS_GESTURE': 5.0, 'PERSON_FALLEN': 8.0}

    def __init__(self):
        self.pose_classifier = PoseClassifier()
        self._last_frame = None
        self._pose_cooldown = {}
        self._pose_history  = {}

    def set_frame(self, frame):
        self._last_frame = frame

    def analyze_patterns(self, tracks, people_count=0):
        import time
        import collections
        patterns = []

        all_tracks = list(tracks)
        confirmed  = [t for t in all_tracks if t.is_confirmed and len(t.positions) >= 2]

        for track in all_tracks:
            if track.class_name != 'person':
                continue
            if self._last_frame is None:
                continue
            tid  = track.track_id
            pose = self.pose_classifier.classify(self._last_frame, track.bbox)
            if pose:
                print(f'[POSE] Track {tid} -> {pose}')
            if tid not in self._pose_history:
                self._pose_history[tid] = collections.deque(maxlen=10)
            self._pose_history[tid].append(pose)

            if pose and pose in self.POSE_SEVERITY:
                history  = list(self._pose_history[tid])
                count    = sum(1 for p in history if p == pose)
                required = self.CONFIRM_FRAMES.get(pose, 1)
                if count < required:
                    continue
                now = time.time()
                track_cooldowns = self._pose_cooldown.setdefault(tid, {})
                if now - track_cooldowns.get(pose, 0) < self.COOLDOWN.get(pose, 2.0):
                    continue
                track_cooldowns[pose] = now
                sev, detail = self.POSE_SEVERITY[pose]
                print(f'[POSE] ALERT: {pose} track {tid}')
                patterns.append({
                    'pattern': pose, 'severity': sev,
                    'detail': f'ID:{tid} - {detail}',
                    'track_id': tid, 'class': 'person',
                    'dwell_time': round(track.dwell_time, 1),
                    'source': 'mediapipe', 'confidence_frames': count,
                })

        for track in confirmed:
            if track.class_name == 'person':
                continue
            p = self._classify_movement(track)
            if p:
                p['source'] = 'geometric'
                patterns.append({**p, 'track_id': track.track_id,
                                  'class': track.class_name,
                                  'dwell_time': round(track.dwell_time, 1)})

        people = [t for t in confirmed if t.class_name == 'person']
        patterns += self._detect_group_patterns(people, people_count)

        # SOS: open palm detection (skin blob in upper frame)
        if self._last_frame is not None:
            import time
            now = time.time()
            if now - self._pose_cooldown.get('sos_palm', 0) > 5.0:
                if detect_palm_sos(self._last_frame):
                    self._pose_cooldown['sos_palm'] = now
                    print('[SOS] Palm gesture detected - ALERT!')
                    patterns.append({
                        'pattern': 'SOS_GESTURE',
                        'severity': 'CRITICAL',
                        'detail': 'SOS open palm gesture detected - person may be in danger',
                        'track_id': None, 'class': 'person',
                        'dwell_time': 0, 'source': 'palm_detection',
                        'confidence_frames': 1,
                    })

        return patterns

    def _classify_movement(self, track):
        positions = track.positions
        dwell     = track.dwell_time
        speed     = track.speed
        distance  = track.total_distance

        if dwell > 45 and distance < 25:
            return {'pattern': 'LOITERING', 'severity': 'HIGH',
                    'detail': f'ID:{track.track_id} stationary {int(dwell)}s'}
        if len(positions) >= 10 and dwell > 20 and self._is_pacing(positions):
            return {'pattern': 'PACING', 'severity': 'MEDIUM',
                    'detail': f'ID:{track.track_id} pacing back and forth'}
        if len(positions) >= 5 and dwell > 3:
            recent_speeds = []
            for i in range(1, min(6, len(positions))):
                dx = positions[-i][0] - positions[-i-1][0]
                dy = positions[-i][1] - positions[-i-1][1]
                recent_speeds.append((dx**2 + dy**2)**0.5)
            if len(recent_speeds) >= 4 and sum(s > 55 for s in recent_speeds) >= 4:
                return {'pattern': 'RUNNING', 'severity': 'MEDIUM',
                        'detail': f'ID:{track.track_id} running at high speed'}
        if len(positions) >= 10 and self._is_erratic(positions):
            return {'pattern': 'ERRATIC_MOVEMENT', 'severity': 'HIGH',
                    'detail': f'ID:{track.track_id} erratic movement'}
        if len(positions) >= 12 and self._is_perimeter_scan(positions):
            return {'pattern': 'PERIMETER_SCANNING', 'severity': 'HIGH',
                    'detail': f'ID:{track.track_id} scanning perimeter'}
        if 2 < speed < 7 and dwell > 30 and distance > 50:
            return {'pattern': 'SLOW_STALKING', 'severity': 'HIGH',
                    'detail': f'ID:{track.track_id} slow deliberate movement'}
        return None

    def _is_pacing(self, positions):
        xs = [p[0] for p in positions]
        changes = 0
        for i in range(2, len(xs)):
            if (xs[i-1] - xs[i-2]) * (xs[i] - xs[i-1]) < -50:
                changes += 1
        return changes >= 3

    def _is_erratic(self, positions):
        angles = []
        for i in range(2, len(positions)):
            dx1 = positions[i-1][0] - positions[i-2][0]
            dy1 = positions[i-1][1] - positions[i-2][1]
            dx2 = positions[i][0]   - positions[i-1][0]
            dy2 = positions[i][1]   - positions[i-1][1]
            if (dx1**2 + dy1**2) > 4 and (dx2**2 + dy2**2) > 4:
                dot = dx1*dx2 + dy1*dy2
                mag = ((dx1**2+dy1**2)**0.5) * ((dx2**2+dy2**2)**0.5)
                if mag > 0:
                    angles.append(abs(np.arccos(np.clip(dot/mag, -1, 1))))
        return bool(angles) and np.mean(angles) > 1.8

    def _is_perimeter_scan(self, positions):
        edge_count = sum(1 for p in positions
                         if p[0] < 80 or p[0] > 560 or p[1] < 60 or p[1] > 420)
        return edge_count / len(positions) > 0.6

    def _detect_group_patterns(self, people_tracks, raw_people_count=0):
        patterns = []
        if len(people_tracks) < 2:
            return patterns
        import time
        now = time.time()

        for i in range(len(people_tracks)):
            for j in range(i + 1, len(people_tracks)):
                t1, t2 = people_tracks[i], people_tracks[j]
                if not t1.positions or not t2.positions:
                    continue
                p1, p2 = t1.positions[-1], t2.positions[-1]
                dist = ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)**0.5

                def overlap(b1, b2):
                    ax1,ay1,ax2,ay2 = b1; bx1,by1,bx2,by2 = b2
                    return ax1<bx2 and ax2>bx1 and ay1<by2 and ay2>by1

                avg_h = ((t1.bbox[3]-t1.bbox[1]) + (t2.bbox[3]-t2.bbox[1])) / 2
                bboxes_overlap = overlap(t1.bbox, t2.bbox)
                very_close     = dist < avg_h * 0.6

                if bboxes_overlap or very_close:
                    key  = f'aggression_{min(t1.track_id,t2.track_id)}_{max(t1.track_id,t2.track_id)}'
                    last = self._pose_cooldown.get(key, 0)
                    if now - last < 2.0:
                        continue
                    self._pose_cooldown[key] = now
                    detail = (f'ID:{t1.track_id} & ID:{t2.track_id} - '
                              f'{"physical contact" if bboxes_overlap else "confrontation proximity"}')
                    patterns.append({
                        'pattern': 'FIGHTING_POSE', 'severity': 'HIGH',
                        'detail': detail, 'track_id': t1.track_id,
                        'class': 'person', 'dwell_time': 0,
                        'source': 'proximity', 'confidence_frames': 1,
                    })

        if len(people_tracks) >= 4:
            centers  = [t.positions[-1] for t in people_tracks]
            avg_x    = np.mean([c[0] for c in centers])
            avg_y    = np.mean([c[1] for c in centers])
            avg_dist = np.mean([((c[0]-avg_x)**2+(c[1]-avg_y)**2)**0.5 for c in centers])
            if avg_dist < 80:
                patterns.append({
                    'pattern': 'CROWD_FORMATION', 'severity': 'MEDIUM',
                    'detail': f'{len(people_tracks)} people converging',
                    'track_id': None, 'class': 'group',
                    'dwell_time': 0, 'source': 'geometric'
                })

        effective_count = max(len(people_tracks), raw_people_count)
        if effective_count >= 30:
            key = 'stampede_density'
            if now - self._pose_cooldown.get(key, 0) > 10.0:
                self._pose_cooldown[key] = now
                patterns.append({
                    'pattern': 'STAMPEDE_RISK', 'severity': 'CRITICAL',
                    'detail': f'{effective_count} people - critical crowd density',
                    'track_id': None, 'class': 'group',
                    'dwell_time': 0, 'source': 'density'
                })

        if len(people_tracks) >= 3:
            fast_movers = [t for t in people_tracks if t.speed > 18 and len(t.positions) >= 3]
            if len(fast_movers) >= 3:
                directions = []
                for t in fast_movers:
                    dx = t.positions[-1][0] - t.positions[-3][0]
                    dy = t.positions[-1][1] - t.positions[-3][1]
                    if (dx**2 + dy**2) > 0:
                        directions.append((dx, dy))
                if len(directions) >= 2:
                    avg_dx = np.mean([d[0] for d in directions])
                    avg_dy = np.mean([d[1] for d in directions])
                    aligned = sum(1 for d in directions if (d[0]*avg_dx + d[1]*avg_dy) > 0)
                    if aligned >= len(directions) * 0.6:
                        key = 'stampede'
                        if now - self._pose_cooldown.get(key, 0) > 10.0:
                            self._pose_cooldown[key] = now
                            patterns.append({
                                'pattern': 'STAMPEDE_RISK', 'severity': 'CRITICAL',
                                'detail': f'{len(fast_movers)} people running same direction',
                                'track_id': None, 'class': 'group',
                                'dwell_time': 0, 'source': 'geometric'
                            })
        return patterns

    def _is_tailgating(self, t1, t2):
        p1, p2 = t1.positions[-1], t2.positions[-1]
        dist = ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)**0.5
        if dist > 100:
            return False
        if len(t1.positions) < 3 or len(t2.positions) < 3:
            return False
        dx1 = t1.positions[-1][0] - t1.positions[-3][0]
        dy1 = t1.positions[-1][1] - t1.positions[-3][1]
        dx2 = t2.positions[-1][0] - t2.positions[-3][0]
        dy2 = t2.positions[-1][1] - t2.positions[-3][1]
        dot = dx1*dx2 + dy1*dy2
        mag = ((dx1**2+dy1**2)**0.5) * ((dx2**2+dy2**2)**0.5)
        return mag > 0 and dot/mag > 0.8
