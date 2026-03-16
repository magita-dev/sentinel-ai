import numpy as np
from datetime import datetime
from scipy.optimize import linear_sum_assignment

class Track:
    """Represents a single tracked object"""
    def __init__(self, track_id, bbox, class_name):
        self.track_id = track_id
        self.bbox = bbox
        self.class_name = class_name
        self.first_seen = datetime.now()
        self.last_seen = datetime.now()
        self.positions = [self._center(bbox)]  # trajectory
        self.missed_frames = 0
        self.is_confirmed = False
        self.frame_count = 1

    def _center(self, bbox):
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def update(self, bbox):
        self.bbox = bbox
        self.last_seen = datetime.now()
        self.positions.append(self._center(bbox))
        if len(self.positions) > 50:  # keep last 50 positions
            self.positions.pop(0)
        self.missed_frames = 0
        self.frame_count += 1
        if self.frame_count >= 3:
            self.is_confirmed = True

    @property
    def dwell_time(self):
        """Seconds this object has been tracked"""
        return (datetime.now() - self.first_seen).total_seconds()

    @property
    def speed(self):
        """Estimated movement speed (pixels/frame)"""
        if len(self.positions) < 2:
            return 0
        dx = self.positions[-1][0] - self.positions[-2][0]
        dy = self.positions[-1][1] - self.positions[-2][1]
        return (dx**2 + dy**2) ** 0.5

    @property
    def total_distance(self):
        """Total distance traveled"""
        if len(self.positions) < 2:
            return 0
        dist = 0
        for i in range(1, len(self.positions)):
            dx = self.positions[i][0] - self.positions[i-1][0]
            dy = self.positions[i][1] - self.positions[i-1][1]
            dist += (dx**2 + dy**2) ** 0.5
        return dist


class SimpleTracker:
    """
    IoU-based multi-object tracker (DeepSORT-inspired, no external deps)
    Tracks objects across frames using bounding box overlap
    """
    def __init__(self, max_missed=10, iou_threshold=0.3):
        self.tracks = {}
        self.next_id = 1
        self.max_missed = max_missed
        self.iou_threshold = iou_threshold

    def _iou(self, box1, box2):
        """Calculate Intersection over Union"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
        area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
        union = area1 + area2 - inter

        return inter / union if union > 0 else 0

    def update(self, detections):
        """
        Update tracker with new detections
        detections: list of {'bbox': [x1,y1,x2,y2], 'class': 'person'}
        Returns: list of active tracks
        """
        if not detections:
            # Mark all tracks as missed
            for track in self.tracks.values():
                track.missed_frames += 1
            self._remove_dead_tracks()
            return list(self.tracks.values())

        track_ids = list(self.tracks.keys())
        det_bboxes = [d['bbox'] for d in detections]

        if track_ids:
            # Build IoU cost matrix
            cost_matrix = np.zeros((len(track_ids), len(det_bboxes)))
            for i, tid in enumerate(track_ids):
                for j, bbox in enumerate(det_bboxes):
                    cost_matrix[i][j] = 1 - self._iou(self.tracks[tid].bbox, bbox)

            # Hungarian algorithm for optimal assignment
            row_ind, col_ind = linear_sum_assignment(cost_matrix)

            matched_tracks = set()
            matched_dets = set()

            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r][c] < (1 - self.iou_threshold):
                    self.tracks[track_ids[r]].update(det_bboxes[c])
                    matched_tracks.add(r)
                    matched_dets.add(c)

            # Mark unmatched tracks as missed
            for i, tid in enumerate(track_ids):
                if i not in matched_tracks:
                    self.tracks[tid].missed_frames += 1

            # Create new tracks for unmatched detections
            for j, det in enumerate(detections):
                if j not in matched_dets:
                    self._create_track(det)
        else:
            # No existing tracks, create all new
            for det in detections:
                self._create_track(det)

        self._remove_dead_tracks()
        return list(self.tracks.values())

    def _create_track(self, det):
        track = Track(self.next_id, det['bbox'], det.get('class', 'unknown'))
        self.tracks[self.next_id] = track
        self.next_id += 1

    def _remove_dead_tracks(self):
        dead = [tid for tid, t in self.tracks.items() if t.missed_frames > self.max_missed]
        for tid in dead:
            del self.tracks[tid]


class BehaviorAnalyzer:
    """
    Analyzes tracked objects for behavioral anomalies
    """
    # Thresholds
    LOITERING_SECONDS = 45       # Person in same area > 45s = loitering (was 15s — too many false positives)
    CROWD_THRESHOLD = 5          # More than 5 people = crowd
    SPEED_THRESHOLD = 45         # Pixels/frame - running detection (raised from 35)
    STATIONARY_DISTANCE = 20     # Pixels - considered stationary (tightened from 25)

    def analyze(self, tracks, env_type):
        """
        Analyze all tracks for behavioral anomalies
        Returns list of detected behaviors
        """
        behaviors = []
        people_tracks = [t for t in tracks if t.class_name == 'person' and t.is_confirmed]
        vehicle_tracks = [t for t in tracks if t.class_name in ['car','truck','bus','motorcycle'] and t.is_confirmed]

        # 1. Loitering Detection
        for track in people_tracks:
            if track.dwell_time > self.LOITERING_SECONDS:
                if track.total_distance < self.STATIONARY_DISTANCE * 2:  # truly stationary
                    behaviors.append({
                        'type': 'LOITERING',
                        'severity': 'HIGH',
                        'detail': f'Person #{track.track_id} stationary for {int(track.dwell_time)}s',
                        'track_id': track.track_id
                    })

        # 2. Crowd Density
        if len(people_tracks) >= self.CROWD_THRESHOLD:
            behaviors.append({
                'type': 'CROWD_DENSITY',
                'severity': 'MEDIUM',
                'detail': f'{len(people_tracks)} people detected in frame',
                'track_id': None
            })

        # 3. Running / Fast Movement
        for track in people_tracks:
            if track.speed > self.SPEED_THRESHOLD:
                behaviors.append({
                    'type': 'RUNNING',
                    'severity': 'MEDIUM',
                    'detail': f'Person #{track.track_id} moving rapidly',
                    'track_id': track.track_id
                })

        # 4. Environment-specific rules
        if env_type == 'school' and len(people_tracks) > 0:
            hour = datetime.now().hour
            if hour >= 18 or hour <= 6:
                behaviors.append({
                    'type': 'AFTER_HOURS_PRESENCE',
                    'severity': 'HIGH',
                    'detail': f'{len(people_tracks)} people detected after school hours',
                    'track_id': None
                })

        if env_type == 'parking' and len(vehicle_tracks) > 5:
            behaviors.append({
                'type': 'UNUSUAL_VEHICLE_ACTIVITY',
                'severity': 'MEDIUM',
                'detail': f'{len(vehicle_tracks)} vehicles detected simultaneously',
                'track_id': None
            })

        # 5. Abandoned object proxy (stationary non-person object)
        if env_type in ['mall', 'office']:
            for track in tracks:
                if track.class_name not in ['person', 'car', 'truck', 'bus', 'motorcycle']:
                    if track.dwell_time > 60 and track.total_distance < 5:
                        behaviors.append({
                            'type': 'ABANDONED_OBJECT',
                            'severity': 'HIGH',
                            'detail': f'Stationary {track.class_name} for {int(track.dwell_time)}s',
                            'track_id': track.track_id
                        })

        return behaviors

    def get_trajectory_data(self, tracks):
        """Get trajectory data for visualization"""
        trajectories = []
        for track in tracks:
            if track.is_confirmed and len(track.positions) > 1:
                trajectories.append({
                    'id': track.track_id,
                    'class': track.class_name,
                    'positions': track.positions[-20:],  # last 20 positions
                    'dwell_time': round(track.dwell_time, 1),
                    'speed': round(track.speed, 1)
                })
        return trajectories
