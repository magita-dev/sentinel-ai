import random
from datetime import datetime

class ThreatDetector:
    def __init__(self):
        # Suspicious behavior patterns per environment
        self.behavior_rules = {
            'office': ['loitering', 'tailgating', 'after_hours', 'restricted_zone'],
            'mall': ['abandoned_object', 'overcrowding', 'shoplifting', 'loitering'],
            'school': ['stranger', 'aggressive', 'after_hours', 'restricted_zone'],
            'apartment': ['unknown_vehicle', 'forced_entry', 'loitering', 'night_activity'],
            'community': ['crowd_anomaly', 'suspicious_vehicle', 'disturbance', 'loitering'],
            'parking': ['stolen_vehicle', 'unauthorized', 'suspicious_activity', 'vandalism']
        }

    def analyze_frame(self, frame_data, env_type, rules):
        """Simulate AI analysis of video frame"""
        # In production: replace with actual YOLO inference
        people_count = random.randint(0, 15)
        vehicle_count = random.randint(0, 8)
        threat_score = self.calculate_threat_score({'people': people_count, 'vehicles': vehicle_count}, env_type)
        anomalies = self._detect_anomalies(env_type, people_count)

        return {
            'people_count': people_count,
            'vehicle_count': vehicle_count,
            'threat_score': threat_score,
            'anomalies': anomalies,
            'threat_detected': threat_score > 50,
            'alert_type': anomalies[0] if anomalies else 'Normal',
            'severity': 'HIGH' if threat_score > 70 else 'MEDIUM' if threat_score > 40 else 'LOW',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'recommendation': self._get_recommendation(env_type, threat_score)
        }

    def calculate_threat_score(self, data, env_type):
        """Calculate threat probability score 0-100"""
        score = 0
        people = data.get('people', 0)
        vehicles = data.get('vehicles', 0)
        hour = datetime.now().hour

        # Time-based risk
        if hour >= 22 or hour <= 5:
            score += 30  # Night time = higher risk

        # Crowd density
        if people > 10:
            score += 20
        elif people > 5:
            score += 10

        # Environment-specific scoring
        env_scores = {
            'office': 15 if hour >= 20 else 5,
            'school': 25 if hour >= 18 else 5,
            'parking': 20 if hour >= 21 else 5,
            'apartment': 15 if hour >= 23 else 5,
            'mall': 10 if people > 8 else 5,
            'community': 10
        }
        score += env_scores.get(env_type, 10)

        # Vehicle anomaly
        if vehicles > 5:
            score += 15

        return min(score, 100)

    def _detect_anomalies(self, env_type, people_count):
        """Detect anomalies based on environment rules"""
        anomalies = []
        hour = datetime.now().hour
        rules = self.behavior_rules.get(env_type, [])

        if hour >= 22 or hour <= 5:
            anomalies.append('After-hours activity detected')
        if people_count > 10:
            anomalies.append('High crowd density')
        if people_count == 0 and env_type in ['mall', 'office']:
            anomalies.append('Area unexpectedly empty')

        return anomalies

    def _get_recommendation(self, env_type, score):
        if score > 70:
            return 'IMMEDIATE ACTION: Dispatch security personnel'
        elif score > 40:
            return 'MONITOR CLOSELY: Increase surveillance frequency'
        else:
            return 'NORMAL: Continue standard monitoring'
