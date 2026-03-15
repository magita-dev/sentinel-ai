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
