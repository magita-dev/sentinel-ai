import os
import cv2
import json
import numpy as np
from datetime import datetime
from modules.database import Database

FORENSICS_DIR = 'forensics'

class ForensicLogger:
    """
    Captures snapshots and logs structured incident records
    every time a suspicious event is detected.
    """

    def __init__(self):
        self.db = Database()
        os.makedirs(FORENSICS_DIR, exist_ok=True)

    def _snapshot_path(self, ts_str, event_type):
        date_dir = os.path.join(FORENSICS_DIR, ts_str[:10])
        os.makedirs(date_dir, exist_ok=True)
        safe_event = event_type.replace(' ', '_').replace('/', '_')[:30]
        filename = f"event_{ts_str[11:13]}{ts_str[14:16]}_{safe_event}.jpg"
        return os.path.join(date_dir, filename)

    def _video_path(self, ts_str, event_type):
        date_dir = os.path.join(FORENSICS_DIR, ts_str[:10])
        os.makedirs(date_dir, exist_ok=True)
        safe_event = event_type.replace(' ', '_').replace('/', '_')[:30]
        filename = f"event_{ts_str[11:13]}{ts_str[14:16]}_{safe_event}.mp4"
        return os.path.join(date_dir, filename)

    def save_snapshot(self, frame, ts_str, event_type):
        """Save a JPEG snapshot from an OpenCV frame. Returns path or ''."""
        if frame is None:
            return ''
        try:
            path = self._snapshot_path(ts_str, event_type)
            cv2.imwrite(path, frame)
            return path
        except Exception as e:
            print(f"[ForensicLogger] snapshot error: {e}")
            return ''

    def log_event(self, event_type, env_type, camera_id, severity,
                  frame=None, person_id='Unknown', duration='',
                  zone='', crowd_size=0, location=None, extra=None):
        """
        Create a structured forensic incident record.
        Saves snapshot if frame is provided.
        Returns the saved incident dict.
        """
        ts = datetime.now()
        ts_str = ts.strftime('%Y-%m-%dT%H:%M:%S')

        snapshot_path = self.save_snapshot(frame, ts_str.replace(':', ''), event_type)

        if location is None:
            from modules.alert_dispatcher import POLICE_STATIONS
            station = POLICE_STATIONS.get(env_type, {})
            location = {'lat': station.get('lat', 0.0), 'lon': station.get('lng', 0.0)}

        incident = {
            'timestamp': ts_str,
            'event_type': event_type,
            'camera_id': camera_id,
            'location': location,
            'person_id': person_id,
            'snapshot_path': snapshot_path,
            'video_path': '',
            'duration': duration,
            'zone': zone,
            'crowd_size': crowd_size,
            'severity': severity,
            'env_type': env_type,
            'extra': extra or {}
        }

        incident['id'] = self.db.save_incident(incident)
        return incident

    def log_from_behavior(self, behavior, env_type, camera_id, frame=None, crowd_size=0):
        """Convenience: log a forensic event from a behavior dict."""
        return self.log_event(
            event_type=behavior.get('type', 'Unknown').replace('_', ' ').title(),
            env_type=env_type,
            camera_id=camera_id,
            severity=behavior.get('severity', 'LOW'),
            frame=frame,
            person_id=f"Track #{behavior.get('track_id', 'N/A')}",
            duration=behavior.get('duration', ''),
            zone=behavior.get('zone', env_type),
            crowd_size=crowd_size,
            extra={'detail': behavior.get('detail', '')}
        )

    def log_from_alert(self, alert, env_type, camera_id, frame=None, crowd_size=0):
        """Convenience: log a forensic event from a safety alert dict."""
        return self.log_event(
            event_type=alert.get('alert_type', 'Unknown').replace('_', ' ').title(),
            env_type=env_type,
            camera_id=camera_id,
            severity=alert.get('severity', 'LOW'),
            frame=frame,
            person_id=alert.get('person_id', 'Unknown'),
            duration=alert.get('duration', ''),
            zone=alert.get('location', env_type),
            crowd_size=crowd_size,
            extra={'message': alert.get('message', ''), 'detail': alert.get('detail', '')}
        )
