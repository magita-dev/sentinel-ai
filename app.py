from flask import Flask, render_template, request, jsonify, Response
from flask_cors import CORS
import cv2
import json
import os
from datetime import datetime
from modules.database import Database
from modules.detector import ThreatDetector
from modules.safety_monitor import SafetyMonitor
from modules.alert_dispatcher import AlertDispatcher

app = Flask(__name__)
CORS(app)

db = Database()
detector = ThreatDetector()
safety_monitor = SafetyMonitor()
dispatcher = AlertDispatcher()

ENVIRONMENTS = {
    'office': {
        'name': 'Office / Industry',
        'icon': '🏢',
        'rules': ['No loitering in server rooms', 'Restricted zone access', 'Tailgating detection', 'After-hours intrusion'],
        'alerts': ['Unauthorized access', 'Credential misuse', 'Suspicious behavior near assets']
    },
    'mall': {
        'name': 'Shopping Mall',
        'icon': '🛍️',
        'rules': ['Crowd density monitoring', 'Abandoned object detection', 'Shoplifting behavior', 'Emergency exit monitoring'],
        'alerts': ['Overcrowding', 'Abandoned bag', 'Suspicious loitering']
    },
    'school': {
        'name': 'School / Campus',
        'icon': '🏫',
        'rules': ['Stranger detection', 'Bullying behavior', 'Restricted area access', 'After-hours presence'],
        'alerts': ['Unknown person detected', 'Aggressive behavior', 'Unauthorized entry']
    },
    'apartment': {
        'name': 'Apartment / Residential',
        'icon': '🏠',
        'rules': ['Visitor monitoring', 'Parking surveillance', 'Common area safety', 'Night patrol'],
        'alerts': ['Unknown vehicle', 'Suspicious person', 'Forced entry attempt']
    },
    'community': {
        'name': 'Community / Public',
        'icon': '🏘️',
        'rules': ['Public safety monitoring', 'Traffic management', 'Crowd control', 'Emergency response'],
        'alerts': ['Crowd anomaly', 'Suspicious vehicle', 'Public disturbance']
    },
    'parking': {
        'name': 'Parking Facility',
        'icon': '🅿️',
        'rules': ['Vehicle counting', 'ANPR monitoring', 'Unauthorized parking', 'Theft prevention'],
        'alerts': ['Stolen vehicle match', 'Unauthorized access', 'Suspicious activity']
    }
}

@app.route('/')
def index():
    return render_template('index.html', environments=ENVIRONMENTS)

@app.route('/dashboard/<env_type>')
def dashboard(env_type):
    if env_type not in ENVIRONMENTS:
        return "Environment not found", 404
    env = ENVIRONMENTS[env_type]
    stats = db.get_stats(env_type)
    alerts = db.get_recent_alerts(env_type)
    return render_template('dashboard.html', env=env, env_type=env_type, stats=stats, alerts=alerts)

@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.json
    env_type = data.get('env_type', 'office')
    frame_data = data.get('frame', '')
    location = data.get('location', f'{ENVIRONMENTS[env_type]["name"]} - Camera 1')

    # Run YOLO + behavioral analysis
    result = detector.analyze_frame(frame_data, env_type, ENVIRONMENTS[env_type]['rules'])

    # Run safety monitoring (women + animal safety)
    safety_alerts = safety_monitor.analyze_safety(
        detector.tracker.tracks.values(), env_type, location
    )

    # Auto-dispatch HIGH/CRITICAL alerts to police
    dispatches = []
    for alert in safety_alerts:
        if alert['severity'] in ['HIGH', 'CRITICAL']:
            dispatch_result = dispatcher.dispatch(alert, env_type)
            alert['dispatch_result'] = dispatch_result
            dispatches.append(dispatch_result)
            db.save_alert(env_type, alert)

    result['safety_alerts'] = safety_alerts
    result['dispatches'] = dispatches

    if result.get('threat_detected'):
        db.save_alert(env_type, result)

    return jsonify(result)

@app.route('/api/dispatch_log', methods=['GET'])
def get_dispatch_log():
    return jsonify(dispatcher.get_dispatch_log())

@app.route('/api/stats/<env_type>')
def get_stats(env_type):
    return jsonify(db.get_stats(env_type))

@app.route('/api/alerts/<env_type>')
def get_alerts(env_type):
    return jsonify(db.get_recent_alerts(env_type))

@app.route('/api/threat_score/<env_type>', methods=['POST'])
def threat_score(env_type):
    data = request.json
    score = detector.calculate_threat_score(data, env_type)
    return jsonify({'threat_score': score, 'level': 'HIGH' if score > 70 else 'MEDIUM' if score > 40 else 'LOW'})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("🚀 SENTINEL AI Starting...")
    print(f"📊 Dashboard: http://localhost:{port}")
    app.run(debug=False, host='0.0.0.0', port=port)
