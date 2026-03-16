from flask import Flask, render_template, request, jsonify, Response, send_file
from flask_cors import CORS
import cv2
import json
import os
from datetime import datetime
from modules.database import Database
from modules.detector import ThreatDetector
from modules.safety_monitor import SafetyMonitor
from modules.alert_dispatcher import AlertDispatcher
from modules.forensic_logger import ForensicLogger
from modules.threat_detector_advanced import MaskDetector, WeaponDetector, ThiefDetector, HealthcareMonitor
from modules.webcam import webcam
from modules.file_analyzer import analyze_image, analyze_video

app = Flask(__name__)
CORS(app)

db = Database()
detector = ThreatDetector()
safety_monitor = SafetyMonitor()
dispatcher = AlertDispatcher()
forensic = ForensicLogger()
mask_detector   = MaskDetector()
weapon_detector = WeaponDetector()
thief_detector  = ThiefDetector()
healthcare_monitor = HealthcareMonitor()

# Start webcam on launch
webcam.start()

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
    },
    'healthcare': {
        'name': 'Healthcare / Hospital',
        'icon': '🏥',
        'rules': ['Mask compliance monitoring', 'Patient fall detection', 'Restricted zone access', 'Crowd density control'],
        'alerts': ['Mask violation', 'Patient fallen', 'Unauthorized ICU access', 'Overcrowding']
    }
}

def generate_frames():
    """Stream webcam frames as MJPEG"""
    while True:
        frame = webcam.get_jpeg_frame()
        if frame:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/webcam/detections')
def webcam_detections():
    return jsonify(webcam.get_detections())

@app.route('/')
def index():
    return render_template('index.html', environments=ENVIRONMENTS)

@app.route('/dashboard/<env_type>')
def dashboard(env_type):
    if env_type not in ENVIRONMENTS:
        return "Environment not found", 404
    env = ENVIRONMENTS[env_type]
    webcam.set_environment(env_type, f"{env['name']} - Camera 1")
    stats = db.get_stats(env_type)
    alerts = db.get_recent_alerts(env_type)
    if env_type == 'healthcare':
        return render_template('healthcare_dashboard.html', env=env, env_type=env_type, stats=stats, alerts=alerts)
    return render_template('dashboard.html', env=env, env_type=env_type, stats=stats, alerts=alerts)

@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.json
    env_type = data.get('env_type', 'office')
    frame_data = data.get('frame', '')
    location = data.get('location', f'{ENVIRONMENTS[env_type]["name"]} - Camera 1')
    camera_id = f'CAM_{env_type.upper()}_001'

    # Run YOLO + behavioral analysis
    result = detector.analyze_frame(frame_data, env_type, ENVIRONMENTS[env_type]['rules'])

    # Run safety monitoring (women + animal safety)
    safety_alerts = safety_monitor.analyze_safety(
        detector.tracker.tracks.values(), env_type, location
    )

    # Auto-dispatch HIGH/CRITICAL alerts + log forensic incidents
    dispatches = []
    for alert in safety_alerts:
        if alert['severity'] in ['HIGH', 'CRITICAL']:
            dispatch_result = dispatcher.dispatch(alert, env_type)
            alert['dispatch_result'] = dispatch_result
            dispatches.append(dispatch_result)
            db.save_alert(env_type, alert)
        # Log every safety alert as a forensic incident
        forensic.log_from_alert(alert, env_type, camera_id,
                                crowd_size=result.get('people_count', 0))

    # Log HIGH behavioral detections as forensic incidents
    for behavior in result.get('behaviors', []):
        if behavior.get('severity') in ['HIGH', 'MEDIUM']:
            forensic.log_from_behavior(behavior, env_type, camera_id,
                                       crowd_size=result.get('people_count', 0))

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

# ── Forensic Routes ──────────────────────────────────────────────────────────

@app.route('/api/forensics/incidents')
def get_incidents():
    env_type  = request.args.get('env_type')
    event_type = request.args.get('event_type')
    severity  = request.args.get('severity')
    limit     = int(request.args.get('limit', 50))
    incidents = db.get_incidents(env_type=env_type, event_type=event_type,
                                  severity=severity, limit=limit)
    return jsonify(incidents)

@app.route('/api/forensics/incidents/<int:incident_id>')
def get_incident(incident_id):
    incident = db.get_incident_by_id(incident_id)
    if not incident:
        return jsonify({'error': 'Not found'}), 404
    return jsonify(incident)

@app.route('/api/forensics/snapshot/<int:incident_id>')
def get_snapshot(incident_id):
    incident = db.get_incident_by_id(incident_id)
    if not incident or not incident.get('snapshot_path'):
        return jsonify({'error': 'No snapshot'}), 404
    path = incident['snapshot_path']
    if not os.path.exists(path):
        return jsonify({'error': 'File not found'}), 404
    return send_file(path, mimetype='image/jpeg')

@app.route('/api/forensics/video/<int:incident_id>')
def get_video(incident_id):
    incident = db.get_incident_by_id(incident_id)
    if not incident or not incident.get('video_path'):
        return jsonify({'error': 'No video'}), 404
    path = incident['video_path']
    if not os.path.exists(path):
        return jsonify({'error': 'File not found'}), 404
    return send_file(path, mimetype='video/mp4')

@app.route('/api/forensics/log', methods=['POST'])
def manual_log():
    """Manually log a forensic incident (for demo/testing)."""
    data = request.json
    env_type = data.get('env_type', 'office')
    camera_id = data.get('camera_id', f'CAM_{env_type.upper()}_001')
    incident = forensic.log_event(
        event_type=data.get('event_type', 'Manual Log'),
        env_type=env_type,
        camera_id=camera_id,
        severity=data.get('severity', 'LOW'),
        person_id=data.get('person_id', 'Unknown'),
        duration=data.get('duration', ''),
        zone=data.get('zone', env_type),
        crowd_size=data.get('crowd_size', 0),
        extra=data.get('extra', {})
    )
    return jsonify({'success': True, 'incident': incident})

# ── Advanced Threat Detection Routes ─────────────────────────────────────────

@app.route('/api/advanced/analyze', methods=['POST'])
def advanced_analyze():
    """Mask, weapon, thief, and healthcare detection endpoint."""
    data     = request.json
    env_type = data.get('env_type', 'office')
    tracks   = list(detector.tracker.tracks.values())

    result = {
        'env_type': env_type,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'weapon_alerts': [],
        'thief_alerts': [],
        'mask_compliance': {},
        'healthcare_alerts': []
    }

    # Weapon detection
    result['weapon_alerts'] = weapon_detector.analyze(None, tracks)

    # Thief detection
    result['thief_alerts'] = thief_detector.analyze(tracks, env_type)

    # Healthcare-specific
    if env_type == 'healthcare':
        hc_alerts, compliance = healthcare_monitor.analyze(tracks, None)
        result['healthcare_alerts'] = hc_alerts
        result['mask_compliance']   = compliance
    else:
        # Mask detection for all environments
        person_bboxes = [t.bbox for t in tracks if t.class_name == 'person' and t.is_confirmed]
        mask_results  = mask_detector.detect(None, person_bboxes)
        result['mask_compliance'] = mask_detector.get_compliance_stats(mask_results)

    # Log critical findings
    camera_id = f'CAM_{env_type.upper()}_001'
    for alert in result['weapon_alerts']:
        if alert['severity'] in ['CRITICAL', 'HIGH']:
            forensic.log_event(alert['type'], env_type, camera_id,
                               alert['severity'], extra=alert)
    for alert in result['thief_alerts']:
        if alert['severity'] in ['CRITICAL', 'HIGH']:
            forensic.log_event(alert['type'], env_type, camera_id,
                               alert['severity'], extra=alert)

    return jsonify(result)

@app.route('/api/debug/pose')
def debug_pose():
    """Returns live pose classification debug info for all tracked persons."""
    try:
        with webcam.lock:
            raw = getattr(webcam, '_raw_frame', None)
            frame = raw.copy() if raw is not None else None
            tracks = list(webcam.tracker.tracks.values())
    except Exception as e:
        return jsonify({'error': str(e)})

    if frame is None:
        return jsonify({'error': 'no frame yet — is webcam running?'})

    results = []
    pr = webcam.pattern_recognizer
    for track in tracks:
        if track.class_name != 'person':
            continue
        pose = pr.pose_classifier.classify(frame, track.bbox)
        angles = pr.pose_classifier.get_debug_angles(frame, track.bbox)
        history = list(pr._pose_history.get(track.track_id, []))
        results.append({
            'track_id': track.track_id,
            'is_confirmed': track.is_confirmed,
            'frame_count': track.frame_count,
            'bbox': track.bbox,
            'pose_classified': pose,
            'pose_history': history,
            'angles': angles,
        })

    return jsonify({
        'people_tracked': len(results),
        'latest_patterns': webcam.latest_patterns,
        'tracks': results,
    })

@app.route('/api/debug/gun')
def debug_gun():
    """Returns live gun detection debug info."""
    from modules.threat_detector_advanced import _yolo_gun_detector, _visual_gun_detector
    import numpy as np

    # Safely copy frame under lock
    try:
        with webcam.lock:
            raw = getattr(webcam, '_raw_frame', None)
            frame = raw.copy() if raw is not None else None
    except Exception as lock_err:
        return jsonify({'error': f'lock error: {lock_err}'})

    if frame is None:
        return jsonify({'status': 'no frame yet', 'confirm_frames': _visual_gun_detector._confirm_frames})

    try:
        visual_hits = _yolo_gun_detector.detect(frame)
    except Exception as det_err:
        import traceback
        return jsonify({'error': f'detect error: {det_err}', 'trace': traceback.format_exc()})

    # Convert numpy types to Python native for JSON serialization
    def safe(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, list): return [safe(i) for i in obj]
        if isinstance(obj, dict): return {k: safe(v) for k, v in obj.items()}
        return obj

    return jsonify({
        'yolo_gun_available': _yolo_gun_detector._available,
        'visual_gun_hits': safe(visual_hits),
        'visual_gun_count': len(visual_hits),
        'confirm_frames': _yolo_gun_detector._confirm_frames,
    })

# ── File Upload Analysis Routes ───────────────────────────────────────────────

import tempfile
from modules.pattern_recognition import PatternRecognizer
from modules.threat_detector_advanced import WeaponDetector, ThiefDetector
from modules.tracker import SimpleTracker
from modules.file_analyzer import video_file_stream

@app.route('/api/upload/video_stream', methods=['POST'])
def upload_video_stream():
    """Upload a video and start streaming annotated frames."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    f = request.files['file']
    suffix = os.path.splitext(f.filename)[1] or '.mp4'
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    f.save(tmp.name)
    tmp.close()
    # Start background processing
    video_file_stream.start(
        tmp.name,
        PatternRecognizer(),
        SimpleTracker(),
        WeaponDetector(),
        ThiefDetector(),
    )
    return jsonify({'success': True, 'message': 'Stream started'})

@app.route('/video_file_feed')
def video_file_feed():
    """MJPEG stream of the uploaded video being analyzed."""
    def generate():
        import time
        while True:
            jpeg = video_file_stream.get_jpeg()
            if jpeg:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')
            status = video_file_stream.get_status()
            if not status['running'] and status['progress'] >= 100:
                break
            time.sleep(0.04)
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/upload/video_stream/status')
def video_stream_status():
    return jsonify(video_file_stream.get_status())

@app.route('/api/upload/video_stream/stop', methods=['POST'])
def stop_video_stream():
    video_file_stream.stop()
    return jsonify({'success': True})

@app.route('/api/upload/image', methods=['POST'])
def upload_image():
    """Analyze an uploaded image through the full SENTINEL pipeline."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    f = request.files['file']
    img_bytes = f.read()
    pr = PatternRecognizer()
    tr = SimpleTracker()
    wd = WeaponDetector()
    td = ThiefDetector()
    jpeg, results = analyze_image(img_bytes, pr, tr, wd, td)
    if jpeg is None:
        return jsonify(results), 400
    import base64
    results['annotated_image'] = 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode()
    return jsonify(results)

@app.route('/api/upload/video', methods=['POST'])
def upload_video():
    """Analyze an uploaded video through the full SENTINEL pipeline."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    f = request.files['file']
    suffix = os.path.splitext(f.filename)[1] or '.mp4'
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        f.save(tmp.name)
        tmp_path = tmp.name
    pr = PatternRecognizer()
    tr = SimpleTracker()
    wd = WeaponDetector()
    td = ThiefDetector()
    _, summary = analyze_video(tmp_path, pr, tr, wd, td)
    os.unlink(tmp_path)
    return jsonify(summary)

# ── Face Authorization Routes ─────────────────────────────────────────────────

from modules.face_auth import face_auth

@app.route('/api/face/register', methods=['POST'])
def face_register():
    """Register a face from an uploaded image file."""
    name = request.form.get('name', '').strip()
    if not name:
        return jsonify({'success': False, 'message': 'Name is required'}), 400
    if 'file' not in request.files:
        return jsonify({'success': False, 'message': 'No image provided'}), 400
    img_bytes = request.files['file'].read()
    import numpy as np
    nparr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({'success': False, 'message': 'Could not decode image'}), 400
    ok, msg = face_auth.register(name, frame)
    return jsonify({'success': ok, 'message': msg})

@app.route('/api/face/register_live', methods=['POST'])
def face_register_live():
    """Register a face from the current live webcam frame."""
    name = (request.json or {}).get('name', '').strip()
    if not name:
        return jsonify({'success': False, 'message': 'Name is required'}), 400
    with webcam.lock:
        raw = getattr(webcam, '_raw_frame', None)
        frame = raw.copy() if raw is not None else None
    if frame is None:
        return jsonify({'success': False, 'message': 'No webcam frame available'}), 400
    ok, msg = face_auth.register(name, frame)
    return jsonify({'success': ok, 'message': msg})

@app.route('/api/face/list')
def face_list():
    return jsonify(face_auth.list_registered())

@app.route('/api/face/delete', methods=['POST'])
def face_delete():
    name = (request.json or {}).get('name', '')
    face_auth.delete(name)
    return jsonify({'success': True})

# ── Crowd Monitor Feed ────────────────────────────────────────────────────────

import threading as _threading
import cv2 as _cv2

_crowd_state = {
    'people_count': 0,
    'stampede': False,
    'alert_msg': '',
    'frame': None,
    'lock': _threading.Lock()
}

def _crowd_monitor_loop(video_path):
    """Process a video file and update crowd state."""
    cap = _cv2.VideoCapture(video_path if video_path else 0)
    try:
        from ultralytics import YOLO as _YOLO
        _model = _YOLO('yolov8n.pt')
    except Exception:
        return

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            cap.set(_cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        results = _model(frame, verbose=False)[0]
        count = sum(
            1 for box in results.boxes
            if int(box.cls[0]) == 0 and float(box.conf[0]) >= 0.25
        )

        annotated = frame.copy()
        stampede = count >= 30
        color = (0, 0, 255) if stampede else (0, 200, 100)
        label = f'PEOPLE: {count}  {"!! STAMPEDE RISK !!" if stampede else "NORMAL"}'
        _cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 45), (0, 0, 0), -1)
        _cv2.putText(annotated, label, (10, 30), _cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # Draw person boxes
        for box in results.boxes:
            if int(box.cls[0]) == 0 and float(box.conf[0]) >= 0.25:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                _cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1)

        _, jpeg = _cv2.imencode('.jpg', annotated, [_cv2.IMWRITE_JPEG_QUALITY, 75])

        with _crowd_state['lock']:
            _crowd_state['people_count'] = count
            _crowd_state['stampede'] = stampede
            _crowd_state['alert_msg'] = 'STAMPEDE RISK DETECTED' if stampede else ''
            _crowd_state['frame'] = jpeg.tobytes()

        import time
        time.sleep(0.04)

    cap.release()

_crowd_thread = None

@app.route('/crowd')
def crowd_monitor():
    return render_template('crowd_monitor.html')

@app.route('/api/crowd/start', methods=['POST'])
def crowd_start():
    global _crowd_thread
    f = request.files.get('video')
    path = None
    if f:
        import tempfile, os
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        f.save(tmp.name)
        path = tmp.name
    if _crowd_thread and _crowd_thread.is_alive():
        return jsonify({'success': True, 'message': 'Already running'})
    _crowd_thread = _threading.Thread(target=_crowd_monitor_loop, args=(path,), daemon=True)
    _crowd_thread.start()
    return jsonify({'success': True})

@app.route('/crowd_feed')
def crowd_feed():
    def generate():
        while True:
            with _crowd_state['lock']:
                frame = _crowd_state.get('frame')
            if frame:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            import time
            time.sleep(0.04)
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/crowd/status')
def crowd_status():
    with _crowd_state['lock']:
        return jsonify({
            'people_count': _crowd_state['people_count'],
            'stampede': _crowd_state['stampede'],
            'alert_msg': _crowd_state['alert_msg'],
        })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("🚀 SENTINEL AI Starting...")
    print(f"📊 Dashboard: http://localhost:{port}")
    app.run(debug=False, host='0.0.0.0', port=port)

