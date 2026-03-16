import cv2
import numpy as np
import threading
import time
import collections
from datetime import datetime
from modules.tracker import SimpleTracker, BehaviorAnalyzer
from modules.safety_monitor import SafetyMonitor
from modules.alert_dispatcher import AlertDispatcher
from modules.anpr import anpr
from modules.pattern_recognition import PatternRecognizer
from modules.threat_detector_advanced import MaskDetector, WeaponDetector, ThiefDetector
from modules.forensic_logger import ForensicLogger
from modules.face_auth import face_auth

try:
    from ultralytics import YOLO
    model = YOLO('yolov8n.pt')
    YOLO_AVAILABLE = True
except:
    YOLO_AVAILABLE = False

VEHICLE_CLASSES = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck', 1: 'bicycle'}
PERSON_CLASS = 0
ANIMAL_CLASSES = {15: 'cat', 16: 'dog', 17: 'horse'}

COLORS = {
    'person':     (0, 255, 128),
    'car':        (0, 200, 255),
    'truck':      (0, 100, 255),
    'bus':        (255, 165, 0),
    'motorcycle': (255, 0, 255),
    'bicycle':    (200, 200, 0),
    'dog':        (0, 165, 255),
    'cat':        (255, 100, 100),
}

class WebcamStream:
    def __init__(self):
        self.cap = None
        self.annotated_frame = None
        self.running = False
        self.lock = threading.Lock()
        self.latest_detections = {}
        self.latest_behaviors = []
        self.latest_patterns = []
        self.latest_safety_alerts = []
        self.latest_plates = []
        self.latest_mask_results = []
        self.latest_weapon_alerts = []
        self.latest_thief_alerts = []
        self.latest_face_auth = []
        self.thread = None

        # Behavior analytics pipeline
        self.tracker = SimpleTracker()
        self.behavior_analyzer = BehaviorAnalyzer()
        self.pattern_recognizer = PatternRecognizer()
        self.safety_monitor = SafetyMonitor()
        self.dispatcher = AlertDispatcher()
        self.mask_detector = MaskDetector()
        self.weapon_detector = WeaponDetector()
        self.thief_detector = ThiefDetector()
        self.forensic = ForensicLogger()
        self.env_type = 'community'
        self.location = 'Camera 1'
        # Rolling frame buffer — keeps last ~10s of raw frames for video clips
        self._frame_buffer = collections.deque(maxlen=300)  # 300 frames @ 30fps = 10s
        self._alert_cooldown = {}   # event_type -> last logged timestamp
        # Smoothed counts — rolling window to avoid flickering
        self._people_history = collections.deque(maxlen=10)
        self._vehicle_history = collections.deque(maxlen=10)
        self._animal_history = collections.deque(maxlen=10)
        # Deduplicated active alerts for display (pattern -> last seen time)
        self._active_patterns = {}   # pattern_key -> {data, last_seen}
        self._active_behaviors = {}  # behavior_key -> {data, last_seen}

    def set_environment(self, env_type, location='Camera 1'):
        self.env_type = env_type
        self.location = location

    def start(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.running = True
        self.thread = threading.Thread(target=self._process_loop, daemon=True)
        self.thread.start()
        return True

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()

    def _process_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            # Buffer raw frame for video clip saving
            self._frame_buffer.append(frame.copy())

            annotated, detections, behaviors, patterns, safety_alerts, \
                mask_results, weapon_alerts, thief_alerts, face_results = self._full_pipeline(frame)

            # Run ANPR every 10 frames (performance)
            plates = []
            if hasattr(self, '_frame_count'):
                self._frame_count += 1
            else:
                self._frame_count = 0
            if self._frame_count % 10 == 0:
                plates = anpr.detect_plates(annotated)

            # --- FORENSIC LOGGING for HIGH severity events ---
            self._auto_log_forensics(annotated, behaviors, patterns, weapon_alerts, thief_alerts)

            with self.lock:
                self.annotated_frame = annotated
                self._raw_frame = frame  # store clean frame for ML endpoints
                self.latest_detections = detections
                self.latest_behaviors = behaviors
                self.latest_patterns = patterns
                self.latest_safety_alerts = safety_alerts
                self.latest_mask_results = mask_results
                self.latest_weapon_alerts = weapon_alerts
                self.latest_thief_alerts = thief_alerts
                self.latest_face_auth = face_results
                if plates:
                    self.latest_plates = plates

            time.sleep(0.03)

    def _full_pipeline(self, frame):
        """Full YOLO + Tracking + Behavior + Safety pipeline"""
        if not YOLO_AVAILABLE:
            return frame, {}, [], [], [], [], [], []

        # --- NIGHT VISION: auto-brighten dark frames ---
        frame = self._enhance_night_frame(frame)

        results = model(frame, verbose=False)[0]
        annotated = frame.copy()

        people_count = 0
        vehicle_count = 0
        animal_count = 0
        raw_detections = []
        det_list = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if conf < 0.4:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            bbox = [x1, y1, x2, y2]

            if cls_id == PERSON_CLASS:
                label = 'person'
                people_count += 1
            elif cls_id in VEHICLE_CLASSES:
                label = VEHICLE_CLASSES[cls_id]
                vehicle_count += 1
            elif cls_id in ANIMAL_CLASSES:
                label = ANIMAL_CLASSES[cls_id]
                animal_count += 1
            else:
                continue

            raw_detections.append({'bbox': bbox, 'class': label})
            det_list.append({'type': label, 'confidence': round(conf, 2)})

            color = COLORS.get(label, (255, 255, 255))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label_text = f'{label} {conf:.0%}'
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(annotated, label_text, (x1 + 2, y1 - 4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

        # --- TRACKING ---
        tracks = self.tracker.update(raw_detections)

        # Draw track IDs and trajectories
        for track in tracks:
            if track.is_confirmed:
                cx, cy = map(int, track.positions[-1])
                cv2.putText(annotated, f'ID:{track.track_id} {int(track.dwell_time)}s',
                           (cx - 20, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
                # Draw trajectory
                if len(track.positions) > 2:
                    pts = [(int(p[0]), int(p[1])) for p in track.positions[-15:]]
                    for i in range(1, len(pts)):
                        cv2.line(annotated, pts[i-1], pts[i], (255, 255, 0), 1)

        # --- BEHAVIOR ANALYSIS ---
        behaviors = self.behavior_analyzer.analyze(tracks, self.env_type)

        # --- PATTERN RECOGNITION (MediaPipe Pose ML) ---
        # CRITICAL: pass the RAW frame, not annotated — drawings corrupt MediaPipe landmark detection
        # Also pass smoothed people count from rolling history for better crowd density accuracy
        self._people_history.append(people_count)
        smooth_people_now = round(sum(self._people_history) / len(self._people_history))
        # Crowd density boost: count ALL person boxes at lower confidence (0.25) for stampede check
        crowd_count = sum(
            1 for box in results.boxes
            if int(box.cls[0]) == PERSON_CLASS and float(box.conf[0]) >= 0.25
        )
        effective_people = max(people_count, smooth_people_now, crowd_count)
        self.pattern_recognizer.set_frame(frame)
        patterns = self.pattern_recognizer.analyze_patterns(tracks, effective_people)

        # Draw behavior + pattern warnings on frame
        all_warnings = [(b['type'], b['severity']) for b in behaviors] + \
                       [(p['pattern'], p['severity']) for p in patterns]
        for i, (label, sev) in enumerate(all_warnings[:4]):
            color = (0, 0, 255) if sev == 'HIGH' else (0, 165, 255)
            cv2.putText(annotated, f"! {label.replace('_',' ')}",
                       (10, 60 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # --- SAFETY MONITORING ---
        safety_alerts = self.safety_monitor.analyze_safety(tracks, self.env_type, self.location)
        # Auto-dispatch HIGH/CRITICAL safety alerts
        for alert in safety_alerts:
            if alert['severity'] in ['HIGH', 'CRITICAL']:
                self.dispatcher.dispatch(alert, self.env_type)

        # --- MASK DETECTION ---
        # Use raw frame for ML analysis — annotated frame has drawings that degrade detection
        person_bboxes = [t.bbox for t in tracks if t.class_name == 'person' and t.is_confirmed]
        mask_results = self.mask_detector.detect(frame, person_bboxes)
        compliance = self.mask_detector.get_compliance_stats(mask_results)
        # Draw mask status on frame
        for r in mask_results:
            x1, y1, x2, y2 = [int(v) for v in r['bbox']]
            color = (0, 255, 0) if r['masked'] else (0, 0, 255)
            label = '😷 MASK' if r['masked'] else '⚠ NO MASK'
            cv2.putText(annotated, label, (x1, y2 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # --- WEAPON DETECTION ---
        yolo_boxes = results.boxes if YOLO_AVAILABLE else None
        weapon_alerts = self.weapon_detector.analyze(yolo_boxes, tracks, raw_frame=frame)
        for wa in weapon_alerts:
            if wa['severity'] in ['HIGH', 'CRITICAL']:
                # Draw red bbox for gun detections
                if wa.get('type') == 'GUN_DETECTED' and wa.get('bbox'):
                    gx1, gy1, gx2, gy2 = [int(v) for v in wa['bbox']]
                    # Thick red rectangle
                    cv2.rectangle(annotated, (gx1, gy1), (gx2, gy2), (0, 0, 255), 4)
                    # Filled label background
                    label_txt = f"GUN {int(wa['confidence']*100)}%"
                    (lw, lh), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                    cv2.rectangle(annotated, (gx1, gy1 - lh - 10), (gx1 + lw + 6, gy1), (0, 0, 255), -1)
                    cv2.putText(annotated, label_txt, (gx1 + 3, gy1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                # Warning text on frame
                cv2.putText(annotated, f"! WEAPON: {wa.get('weapon','?').upper()}",
                            (10, annotated.shape[0] - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # --- THIEF DETECTION ---
        thief_alerts = self.thief_detector.analyze(tracks, self.env_type)

        # --- ABANDONED OBJECT DETECTION ---
        abandoned_alerts = self._detect_abandoned_objects(tracks, raw_detections)

        # --- FACE AUTHORIZATION ---
        face_results = face_auth.identify(frame)
        face_auth.draw_results(annotated, face_results)

        # HUD
        self._draw_hud(annotated, people_count, vehicle_count, animal_count,
                       len(behaviors) + len(patterns))

        # Smooth counts using rolling window (avoids per-frame flicker)
        # Note: _people_history already updated above for crowd density check
        self._vehicle_history.append(vehicle_count)
        self._animal_history.append(animal_count)
        smooth_people  = round(sum(self._people_history)  / len(self._people_history))
        smooth_vehicle = round(sum(self._vehicle_history) / len(self._vehicle_history))
        smooth_animal  = round(sum(self._animal_history)  / len(self._animal_history))

        # Compute live threat level from active alerts
        all_sev = [b.get('severity','LOW') for b in behaviors] + [p.get('severity','LOW') for p in patterns] + \
                  [w.get('severity','LOW') for w in weapon_alerts] + [t.get('severity','LOW') for t in thief_alerts]
        if 'CRITICAL' in all_sev:
            threat_level, threat_score = 'CRITICAL', 95
        elif all_sev.count('HIGH') >= 2:
            threat_level, threat_score = 'HIGH', 80
        elif 'HIGH' in all_sev:
            threat_level, threat_score = 'HIGH', 65
        elif 'MEDIUM' in all_sev:
            threat_level, threat_score = 'MEDIUM', 40
        else:
            threat_level, threat_score = 'LOW', 10

        detections = {
            'people_count': smooth_people,
            'vehicle_count': smooth_vehicle,
            'animal_count': smooth_animal,
            'active_tracks': len(tracks),
            'detections': det_list,
            'mask_compliance': compliance,
            'threat_level': threat_level,
            'threat_score': threat_score,
        }

        return annotated, detections, behaviors, patterns, safety_alerts, \
               mask_results, weapon_alerts, thief_alerts + abandoned_alerts, face_results

    def _auto_log_forensics(self, annotated_frame, behaviors, patterns, weapon_alerts, thief_alerts):
        """Auto-log HIGH/CRITICAL events with snapshot + video clip."""
        now = time.time()
        camera_id = f'CAM_{self.env_type.upper()}_001'

        all_events = (
            [(b['type'], b.get('severity','LOW'), b.get('track_id'), b.get('detail',''), b) for b in behaviors] +
            [(p['pattern'], p.get('severity','LOW'), p.get('track_id'), p.get('detail',''), p) for p in patterns] +
            [(w['type'], w.get('severity','LOW'), None, w.get('detail',''), w) for w in weapon_alerts] +
            [(t['type'], t.get('severity','LOW'), t.get('track_id'), t.get('detail',''), t) for t in thief_alerts] +
            [('UNAUTHORIZED_FACE', 'HIGH', None, 'Unrecognized person detected', {}) for f in self.latest_face_auth if f.get('alert')]
        )

        for event_type, severity, track_id, detail, raw in all_events:
            if severity not in ('HIGH', 'CRITICAL'):
                continue
            # Cooldown: log same event type max once per 8s
            last = self._alert_cooldown.get(event_type, 0)
            if now - last < 8:
                continue
            self._alert_cooldown[event_type] = now

            # Save snapshot
            incident = self.forensic.log_event(
                event_type='Gun Detected' if event_type in ('GUN_DETECTED', 'GUN_POSE_DETECTED') else event_type.replace('_', ' ').title(),
                env_type=self.env_type,
                camera_id=camera_id,
                severity=severity,
                frame=annotated_frame,
                person_id=f'Track #{track_id}' if track_id else 'Unknown',
                zone=self.env_type,
                crowd_size=self.latest_detections.get('people_count', 0),
                extra={'detail': detail}
            )

            # Save video clip in background thread (non-blocking)
            if incident and len(self._frame_buffer) > 10:
                frames_copy = list(self._frame_buffer)
                incident_id = incident.get('id')
                threading.Thread(
                    target=self._save_video_clip,
                    args=(frames_copy, incident_id, event_type),
                    daemon=True
                ).start()

    def _save_video_clip(self, frames, incident_id, event_type):
        """Save a video clip from buffered frames. Runs in background thread."""
        try:
            import os
            from datetime import datetime
            ts = datetime.now().strftime('%Y%m%dT%H%M%S')
            date_dir = os.path.join('forensics', datetime.now().strftime('%Y-%m-%d'))
            os.makedirs(date_dir, exist_ok=True)
            safe = event_type.replace(' ', '_')[:25]
            path = os.path.join(date_dir, f'clip_{ts}_{safe}.mp4')

            h, w = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(path, fourcc, 20.0, (w, h))
            for f in frames[-150:]:  # last 5s at ~30fps
                out.write(f)
            out.release()

            # Update incident record with video path
            if incident_id:
                self.forensic.db.update_incident_video(incident_id, path)
        except Exception as e:
            print(f'[VideoClip] error: {e}')

    def _enhance_night_frame(self, frame):
        """Auto-brighten dark frames for night vision effect."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(gray.mean())
        if mean_brightness < 60:  # dark frame
            # CLAHE — contrast limited adaptive histogram equalization
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            # Add subtle green tint for night-vision look
            overlay = enhanced.copy()
            overlay[:, :, 1] = np.clip(overlay[:, :, 1].astype(int) + 15, 0, 255).astype(np.uint8)
            cv2.putText(overlay, '🌙 NIGHT MODE', (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 1)
            return overlay
        return frame

    def _detect_abandoned_objects(self, tracks, raw_detections):
        """Detect objects left unattended for 30+ seconds with no owner nearby."""
        import time
        alerts = []
        now = time.time()

        # Track non-person, non-vehicle objects that stay stationary
        object_classes = {'backpack', 'handbag', 'suitcase', 'umbrella', 'bottle'}
        person_positions = [
            t.positions[-1] for t in tracks
            if t.class_name == 'person' and t.positions
        ]

        for track in tracks:
            if track.class_name not in object_classes:
                continue
            if track.dwell_time < 30:
                continue
            if track.total_distance > 20:
                continue  # object is moving, not abandoned

            # Check if any person is nearby
            if track.positions:
                obj_pos = track.positions[-1]
                near_person = any(
                    ((p[0]-obj_pos[0])**2 + (p[1]-obj_pos[1])**2)**0.5 < 120
                    for p in person_positions
                )
                if not near_person:
                    key = f'abandoned_{track.track_id}'
                    last = self._alert_cooldown.get(key, 0)
                    if now - last > 15:
                        self._alert_cooldown[key] = now
                        alerts.append({
                            'type': 'ABANDONED_OBJECT',
                            'severity': 'HIGH',
                            'track_id': track.track_id,
                            'detail': f'Unattended {track.class_name} left for {int(track.dwell_time)}s — no owner nearby',
                            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        })
        return alerts

    def _draw_hud(self, frame, people, vehicles, animals, behavior_count):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 40), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        cv2.putText(frame, 'SENTINEL AI', (10, 27),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 212, 255), 2)
        stats = f'P:{people} V:{vehicles} A:{animals} Behaviors:{behavior_count}'
        cv2.putText(frame, stats, (w - 320, 27),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)
        cv2.circle(frame, (w - 15, 20), 6, (0, 0, 255), -1)

    def get_jpeg_frame(self):
        with self.lock:
            if self.annotated_frame is None:
                return None
            _, jpeg = cv2.imencode('.jpg', self.annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return jpeg.tobytes()

    def get_detections(self):
        import time
        now = time.time()
        STALE_AFTER = 15.0  # seconds before a pattern/behavior is removed from display

        with self.lock:
            # Update active pattern/behavior caches
            for p in self.latest_patterns:
                key = f"{p.get('pattern')}_{p.get('track_id')}"
                self._active_patterns[key] = {'data': p, 'last_seen': now}
            for b in self.latest_behaviors:
                key = f"{b.get('type')}_{b.get('track_id')}"
                self._active_behaviors[key] = {'data': b, 'last_seen': now}

            # Expire stale entries
            active_patterns  = [v['data'] for v in self._active_patterns.values()  if now - v['last_seen'] < STALE_AFTER]
            active_behaviors = [v['data'] for v in self._active_behaviors.values() if now - v['last_seen'] < STALE_AFTER]

            return {
                **self.latest_detections,
                'behaviors': active_behaviors,
                'patterns': active_patterns,
                'safety_alerts': self.latest_safety_alerts,
                'mask_results': self.latest_mask_results,
                'weapon_alerts': self.latest_weapon_alerts,
                'thief_alerts': self.latest_thief_alerts,
                'face_auth': self.latest_face_auth,
                'plates': self.latest_plates,
                'plate_log': anpr.get_plate_log()
            }

webcam = WebcamStream()
