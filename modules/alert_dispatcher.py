import json
import requests
from datetime import datetime

# Nearest police stations database (demo data - replace with real API)
POLICE_STATIONS = {
    'office':    {'name': 'Central Business District PS', 'phone': '+91-100', 'email': 'cbd.police@example.com', 'lat': 12.9716, 'lng': 77.5946},
    'mall':      {'name': 'Commercial Zone PS',           'phone': '+91-100', 'email': 'cz.police@example.com',  'lat': 12.9352, 'lng': 77.6245},
    'school':    {'name': 'Education Zone PS',            'phone': '+91-100', 'email': 'ez.police@example.com',  'lat': 12.9141, 'lng': 77.6101},
    'apartment': {'name': 'Residential Zone PS',          'phone': '+91-100', 'email': 'rz.police@example.com',  'lat': 12.9279, 'lng': 77.6271},
    'community': {'name': 'Community Outpost PS',         'phone': '+91-100', 'email': 'co.police@example.com',  'lat': 12.9542, 'lng': 77.4908},
    'parking':   {'name': 'Traffic Control PS',           'phone': '+91-100', 'email': 'tc.police@example.com',  'lat': 12.9698, 'lng': 77.7500},
}

ANIMAL_CONTROL = {
    'name': 'City Animal Control Unit',
    'phone': '+91-1962',
    'email': 'animal.control@example.com'
}

class AlertDispatcher:
    """
    Automatically dispatches alerts to nearest police station
    or animal control based on alert type.
    """

    def __init__(self):
        self.dispatch_log = []

    def dispatch(self, alert, env_type):
        """
        Dispatch alert to appropriate authority.
        Returns dispatch result.
        """
        if alert['severity'] not in ['HIGH', 'CRITICAL']:
            return {'dispatched': False, 'reason': 'Severity too low for auto-dispatch'}

        action = alert.get('action', 'POLICE_ALERT')

        if action == 'ANIMAL_CONTROL_ALERT':
            return self._dispatch_to_animal_control(alert, env_type)
        else:
            return self._dispatch_to_police(alert, env_type)

    def _dispatch_to_police(self, alert, env_type):
        """Dispatch to nearest police station"""
        station = POLICE_STATIONS.get(env_type, POLICE_STATIONS['community'])

        dispatch_payload = {
            'incident_type': alert['alert_type'],
            'severity': alert['severity'],
            'location': alert['location'],
            'description': alert['message'],
            'timestamp': alert['timestamp'],
            'camera_id': f'CAM_{env_type.upper()}_001',
            'auto_generated': True,
            'station': station['name']
        }

        # Log the dispatch
        log_entry = {
            'dispatched_to': station['name'],
            'phone': station['phone'],
            'alert_type': alert['alert_type'],
            'severity': alert['severity'],
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'status': 'SENT',
            'payload': dispatch_payload
        }

        self.dispatch_log.append(log_entry)
        self._save_dispatch_log(log_entry)

        # In production: replace with real API call
        # self._send_http_alert(station['email'], dispatch_payload)
        # self._send_sms_alert(station['phone'], alert['message'])

        return {
            'dispatched': True,
            'authority': station['name'],
            'phone': station['phone'],
            'message': f"🚔 Alert dispatched to {station['name']}",
            'timestamp': log_entry['timestamp']
        }

    def _dispatch_to_animal_control(self, alert, env_type):
        """Dispatch to animal control"""
        log_entry = {
            'dispatched_to': ANIMAL_CONTROL['name'],
            'phone': ANIMAL_CONTROL['phone'],
            'alert_type': alert['alert_type'],
            'severity': alert['severity'],
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'status': 'SENT'
        }

        self.dispatch_log.append(log_entry)
        self._save_dispatch_log(log_entry)

        return {
            'dispatched': True,
            'authority': ANIMAL_CONTROL['name'],
            'phone': ANIMAL_CONTROL['phone'],
            'message': f"🐕 Alert dispatched to {ANIMAL_CONTROL['name']}",
            'timestamp': log_entry['timestamp']
        }

    def _save_dispatch_log(self, entry):
        """Save dispatch to file for audit trail"""
        try:
            with open('dispatch_log.json', 'a') as f:
                f.write(json.dumps(entry) + '\n')
        except Exception:
            pass

    def get_dispatch_log(self, limit=20):
        return self.dispatch_log[-limit:]
