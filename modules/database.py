import sqlite3
from datetime import datetime
import json

class Database:
    def __init__(self):
        self.db = 'sentinel.db'
        self.init()

    def conn(self):
        return sqlite3.connect(self.db)

    def init(self):
        c = self.conn()
        cur = c.cursor()
        cur.execute('''CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            env_type TEXT, alert_type TEXT, severity TEXT,
            details TEXT, timestamp TIMESTAMP, threat_score INTEGER
        )''')
        cur.execute('''CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            env_type TEXT, people_count INTEGER, vehicle_count INTEGER,
            faces_detected INTEGER, anomalies TEXT, timestamp TIMESTAMP
        )''')
        cur.execute('''CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            event_type TEXT,
            camera_id TEXT,
            location_lat REAL,
            location_lon REAL,
            person_id TEXT,
            snapshot_path TEXT,
            video_path TEXT,
            duration TEXT,
            zone TEXT,
            crowd_size INTEGER,
            severity TEXT,
            env_type TEXT,
            extra TEXT
        )''')
        c.commit()
        c.close()

    def save_alert(self, env_type, result):
        c = self.conn()
        cur = c.cursor()
        cur.execute('''INSERT INTO alerts (env_type, alert_type, severity, details, timestamp, threat_score)
            VALUES (?, ?, ?, ?, ?, ?)''',
            (env_type, result.get('alert_type', 'Unknown'),
             result.get('severity', 'LOW'), json.dumps(result),
             datetime.now(), result.get('threat_score', 0)))
        c.commit()
        c.close()

    def get_stats(self, env_type):
        c = self.conn()
        cur = c.cursor()
        cur.execute('SELECT COUNT(*) FROM alerts WHERE env_type=?', (env_type,))
        total = cur.fetchone()[0]
        cur.execute('SELECT COUNT(*) FROM alerts WHERE env_type=? AND severity="HIGH"', (env_type,))
        high = cur.fetchone()[0]
        cur.execute('SELECT COUNT(*) FROM alerts WHERE env_type=? AND severity="MEDIUM"', (env_type,))
        medium = cur.fetchone()[0]
        c.close()
        return {'total_alerts': total, 'high_severity': high, 'medium_severity': medium, 'low_severity': total - high - medium}

    def get_recent_alerts(self, env_type, limit=10):
        c = self.conn()
        cur = c.cursor()
        cur.execute('SELECT alert_type, severity, timestamp, threat_score FROM alerts WHERE env_type=? ORDER BY timestamp DESC LIMIT ?', (env_type, limit))
        rows = cur.fetchall()
        c.close()
        return [{'type': r[0], 'severity': r[1], 'time': r[2], 'score': r[3]} for r in rows]

    def save_incident(self, incident):
        c = self.conn()
        cur = c.cursor()
        loc = incident.get('location', {})
        cur.execute('''INSERT INTO incidents
            (timestamp, event_type, camera_id, location_lat, location_lon,
             person_id, snapshot_path, video_path, duration, zone,
             crowd_size, severity, env_type, extra)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
            (incident.get('timestamp', datetime.now().isoformat()),
             incident.get('event_type', 'Unknown'),
             incident.get('camera_id', 'CAM_001'),
             loc.get('lat', 0.0), loc.get('lon', 0.0),
             incident.get('person_id', 'Unknown'),
             incident.get('snapshot_path', ''),
             incident.get('video_path', ''),
             incident.get('duration', ''),
             incident.get('zone', ''),
             incident.get('crowd_size', 0),
             incident.get('severity', 'LOW'),
             incident.get('env_type', ''),
             json.dumps(incident.get('extra', {}))))
        incident_id = cur.lastrowid
        c.commit()
        c.close()
        return incident_id

    def get_incidents(self, env_type=None, event_type=None, severity=None, limit=50):
        c = self.conn()
        cur = c.cursor()
        query = 'SELECT * FROM incidents WHERE 1=1'
        params = []
        if env_type:
            query += ' AND env_type=?'; params.append(env_type)
        if event_type:
            query += ' AND event_type=?'; params.append(event_type)
        if severity:
            query += ' AND severity=?'; params.append(severity)
        query += ' ORDER BY timestamp DESC LIMIT ?'
        params.append(limit)
        cur.execute(query, params)
        rows = cur.fetchall()
        c.close()
        cols = ['id','timestamp','event_type','camera_id','location_lat','location_lon',
                'person_id','snapshot_path','video_path','duration','zone',
                'crowd_size','severity','env_type','extra']
        return [dict(zip(cols, r)) for r in rows]

    def get_incident_by_id(self, incident_id):
        c = self.conn()
        cur = c.cursor()
        cur.execute('SELECT * FROM incidents WHERE id=?', (incident_id,))
        row = cur.fetchone()
        c.close()
        if not row:
            return None
        cols = ['id','timestamp','event_type','camera_id','location_lat','location_lon',
                'person_id','snapshot_path','video_path','duration','zone',
                'crowd_size','severity','env_type','extra']
        return dict(zip(cols, row))

    def update_incident_video(self, incident_id, video_path):
        c = self.conn()
        cur = c.cursor()
        cur.execute('UPDATE incidents SET video_path=? WHERE id=?', (video_path, incident_id))
        c.commit()
        c.close()
