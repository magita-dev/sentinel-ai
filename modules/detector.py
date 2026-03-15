import cv2
import numpy as np
import base64
from datetime import datetime
from modules.tracker import SimpleTracker, BehaviorAnalyzer

# Real YOLO integration using ultralytics
try:
    from ultralytics import YOLO
    model = YOLO('yolov8n.pt')  # Auto-downloads on first run (6MB)
    YOLO_AVAILABLE = True
    print("✅ YOLOv8 loaded successfully")
except Exception as e:
    YOLO_AVAILABLE = False
    print(f"⚠️ YOLO not available, using fallback: {e}")

VEHICLE_CLASSES = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck', 1: 'bicycle'}
PERSON_CLASS = 0

class ThreatDetector:
    def __init__(self):
        self.tracker = SimpleTracker()
        self.behavior_analyzer = BehaviorAnalyzer()
        self.behavior_rules = {
            'office':    ['loitering', 'tailgating', 'after_hours', 'restricted_zone'],
            'mall':      ['abandoned_object', 'overcrowding', 'shoplifting', 'loitering'],
            'school':    ['stranger', 'aggressive', 'after_hours', 'restricted_zone'],
            'apartment': ['unknown_vehicle', 'forced_entry', 'loitering', 'night_activity'],
            'community': ['crowd_anomaly', 'suspicious_vehicle', 'disturbance', 'loitering'],
            'parking':   ['stolen_vehicle', 'unauthorized', 'suspicious_activity', 'vandalism']
        }

    def decode_frame(self, frame_data):
        """Decode base64 image to OpenCV frame"""
        try:
            if ',' in frame_data:
                frame_data = frame_data.split(',')[1]
            img_bytes = base64.b64decode(frame_data)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            return frame
        except Exception:
            return None

    def run_yolo(self, frame):
        """Run YOLOv8 inference on frame"""
        if not YOLO_AVAILABLE or frame is None:
            return self._fallback_detection()

        try:
            results = model(frame, verbose=False)[0]
            people_count = 0
            vehicle_count = 0
            vehicles_detected = []
            detections = []
            raw_detections = []  # for tracker

            for box in results.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                bbox = box.xyxy[0].tolist()
                if conf < 0.4:
                    continue

                if cls_id == PERSON_CLASS:
                    people_count += 1
                    detections.append({'type': 'person', 'confidence': round(conf, 2)})
                    raw_detections.append({'bbox': bbox, 'class': 'person'})

                elif cls_id in VEHICLE_CLASSES:
                    vehicle_count += 1
                    vtype = VEHICLE_CLASSES[cls_id]
                    vehicles_detected.append(vtype)
                    detections.append({'type': vtype, 'confidence': round(conf, 2)})
                    raw_detections.append({'bbox': bbox, 'class': vtype})

            # Update tracker with real detections
            tracks = self.tracker.update(raw_detections)

            return {
                'people_count': people_count,
                'vehicle_count': vehicle_count,
                'vehicles_detected': vehicles_detected,
                'detections': detections,
                'tracks': tracks,
                'yolo_active': True
            }
        except Exception as e:
            print(f"YOLO inference error: {e}")
            return self._fallback_detection()

    def _fallback_detection(self):
        """Fallback when YOLO not available"""
        import random
        return {
            'people_count': random.randint(0, 10),
            'vehicle_count': random.randint(0, 5),
            'vehicles_detected': [],
            'detections': [],
            'yolo_active': False
        }

    def analyze_frame(self, frame_data, env_type, rules):
        """Full analysis pipeline"""
        # Run YOLO detection
        if frame_data and frame_data != 'live':
            frame = self.decode_frame(frame_data)
            yolo_result = self.run_yolo(frame)
        else:
            yolo_result = self._fallback_detection()

        people_count = yolo_result['people_count']
        vehicle_count = yolo_result['vehicle_count']
        tracks = yolo_result.get('tracks', [])

        # Real behavioral analysis using tracker
        behaviors = self.behavior_analyzer.analyze(tracks, env_type)
        trajectories = self.behavior_analyzer.get_trajectory_data(tracks)

        # Calculate threat score
        threat_score = self.calculate_threat_score(
            {'people': people_count, 'vehicles': vehicle_count, 'behaviors': behaviors}, env_type
        )

        # Combine YOLO anomalies + behavioral anomalies
        anomalies = self._detect_anomalies(env_type, people_count, vehicle_count)
        anomalies += [b['detail'] for b in behaviors]

        return {
            'people_count': people_count,
            'vehicle_count': vehicle_count,
            'active_tracks': len(tracks),
            'vehicles_detected': yolo_result.get('vehicles_detected', []),
            'detections': yolo_result.get('detections', []),
            'behaviors': behaviors,
            'trajectories': trajectories,
            'yolo_active': yolo_result.get('yolo_active', False),
            'threat_score': threat_score,
            'anomalies': anomalies,
            'threat_detected': threat_score > 50 or any(b['severity'] == 'HIGH' for b in behaviors),
            'alert_type': behaviors[0]['type'] if behaviors else (anomalies[0] if anomalies else 'Normal Activity'),
            'severity': 'HIGH' if threat_score > 70 else 'MEDIUM' if threat_score > 40 else 'LOW',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'recommendation': self._get_recommendation(env_type, threat_score)
        }

    def calculate_threat_score(self, data, env_type):
        score = 0
        people = data.get('people', 0)
        vehicles = data.get('vehicles', 0)
        behaviors = data.get('behaviors', [])
        hour = datetime.now().hour

        if hour >= 22 or hour <= 5:
            score += 30
        if people > 10:
            score += 20
        elif people > 5:
            score += 10
        if vehicles > 5:
            score += 15

        # Boost score based on real behavioral detections
        for b in behaviors:
            if b['severity'] == 'HIGH':
                score += 25
            elif b['severity'] == 'MEDIUM':
                score += 15

        env_scores = {
            'office': 15 if hour >= 20 else 5,
            'school': 25 if hour >= 18 else 5,
            'parking': 20 if hour >= 21 else 5,
            'apartment': 15 if hour >= 23 else 5,
            'mall': 10 if people > 8 else 5,
            'community': 10
        }
        score += env_scores.get(env_type, 10)
        return min(score, 100)

    def _detect_anomalies(self, env_type, people_count, vehicle_count):
        anomalies = []
        hour = datetime.now().hour

        if hour >= 22 or hour <= 5:
            anomalies.append('After-hours activity detected')
        if people_count > 10:
            anomalies.append('High crowd density detected')
        if vehicle_count > 6:
            anomalies.append('Unusual vehicle concentration')
        if people_count == 0 and env_type in ['mall', 'office'] and 9 <= hour <= 18:
            anomalies.append('Area unexpectedly empty during business hours')

        return anomalies

    def _get_recommendation(self, env_type, score):
        if score > 70:
            return 'IMMEDIATE ACTION: Dispatch security personnel now'
        elif score > 40:
            return 'MONITOR CLOSELY: Increase surveillance frequency'
        else:
            return 'NORMAL: Continue standard monitoring protocol'
