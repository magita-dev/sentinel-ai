"""
Face Authorization - pure OpenCV ORB matching, no dlib/CMake/DeepFace needed.
"""
import os, cv2, numpy as np, threading, time

AUTHORIZED_DIR = os.path.join(os.path.dirname(__file__), '..', 'authorized_faces')
os.makedirs(AUTHORIZED_DIR, exist_ok=True)

_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
_orb = cv2.ORB_create(nfeatures=1000)
_bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

# Must have at least this many good matches to be considered authorized
MATCH_THRESHOLD = 35
# Best match must be this much better than second-best (avoids false positives)
MIN_GAP = 8

def _extract(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (160, 160))
    gray = cv2.equalizeHist(gray)
    _, des = _orb.detectAndCompute(gray, None)
    return des

def _score(d1, d2):
    if d1 is None or d2 is None or len(d1) < 4 or len(d2) < 4:
        return 0
    matches = _bf.match(d1, d2)
    # Only count tight matches
    return len([m for m in matches if m.distance < 55])

class FaceAuth:
    def __init__(self):
        self._lock = threading.Lock()
        self._authorized = {}
        self._last_identify = 0
        self._last_results = []
        self._load_registered()

    def register(self, name, frame):
        safe = name.strip().replace(' ', '_').lower()
        if not safe:
            return False, "Name cannot be empty"
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = _face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(50, 50))
        if len(faces) == 0:
            return False, "No face detected - make sure your face is clearly visible"
        # Use largest detected face
        x, y, w, h = max(faces, key=lambda f: f[2]*f[3])
        pad = int(h * 0.25)
        fh, fw = frame.shape[:2]
        crop = frame[max(0,y-pad):min(fh,y+h+pad), max(0,x-pad):min(fw,x+w+pad)]
        des = _extract(crop)
        if des is None or len(des) < 20:
            return False, "Could not extract face features - try better lighting or move closer"
        path = os.path.join(AUTHORIZED_DIR, safe + '.jpg')
        cv2.imwrite(path, crop)
        np.save(os.path.join(AUTHORIZED_DIR, safe + '.npy'), des)
        with self._lock:
            self._authorized[safe] = {'img_path': path, 'descriptors': des}
        print(f"[FaceAuth] Registered: {name} ({len(des)} keypoints)")
        return True, f"Successfully registered {name}"

    def delete(self, name):
        safe = name.replace(' ', '_').lower()
        for ext in ('.jpg', '.npy'):
            p = os.path.join(AUTHORIZED_DIR, safe + ext)
            if os.path.exists(p): os.remove(p)
        with self._lock:
            self._authorized.pop(safe, None)

    def list_registered(self):
        with self._lock:
            return [{'name': n.replace('_',' ').title(), 'id': n, 'samples': 1} for n in self._authorized]

    def identify(self, frame):
        if frame is None: return []
        now = time.time()
        if now - self._last_identify < 1.5:
            return self._last_results
        self._last_identify = now
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = _face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
            if len(faces) == 0:
                self._last_results = []
                return []
            with self._lock:
                known = dict(self._authorized)
            results = []
            for (x, y, w, h) in faces:
                bbox = [int(x), int(y), int(x+w), int(y+h)]
                crop = frame[y:y+h, x:x+w]
                if crop.size == 0: continue
                qdes = _extract(crop)

                if not known:
                    results.append({'name':'Unknown','authorized':False,'alert':True,'bbox':bbox,'confidence':0.0})
                    continue

                # Score against every registered face
                scores = {n: _score(qdes, data['descriptors']) for n, data in known.items()}
                sorted_scores = sorted(scores.values(), reverse=True)
                best_name = max(scores, key=scores.get)
                best_score = scores[best_name]
                second_score = sorted_scores[1] if len(sorted_scores) > 1 else 0

                # Must beat threshold AND have a clear gap over second-best
                auth = best_score >= MATCH_THRESHOLD and (best_score - second_score) >= MIN_GAP

                print(f"[FaceAuth] best={best_name} score={best_score} 2nd={second_score} auth={auth}")

                results.append({
                    'name': best_name.replace('_',' ').title() if auth else 'Unknown',
                    'authorized': auth,
                    'alert': not auth,
                    'bbox': bbox,
                    'confidence': round(min(1.0, best_score / 80), 2),
                    'score': best_score,
                })
            self._last_results = results
            return results
        except Exception as e:
            print(f"[FaceAuth] identify error: {e}")
            return []

    def draw_results(self, frame, results):
        for r in results:
            x1,y1,x2,y2 = [int(v) for v in r['bbox']]
            color = (0,255,0) if r['authorized'] else (0,0,255)
            label = f"AUTHORIZED: {r['name']}" if r['authorized'] else "UNAUTHORIZED"
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            (tw,th),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1-th-10), (x1+tw+8, y1), color, -1)
            cv2.putText(frame, label, (x1+4, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    def _load_registered(self):
        loaded = 0
        for fname in os.listdir(AUTHORIZED_DIR):
            if not fname.endswith('.npy'): continue
            name = fname[:-4]
            try:
                des = np.load(os.path.join(AUTHORIZED_DIR, fname))
                img_path = os.path.join(AUTHORIZED_DIR, name + '.jpg')
                self._authorized[name] = {'img_path': img_path, 'descriptors': des}
                loaded += 1
            except Exception as e:
                print(f"[FaceAuth] load error {fname}: {e}")
        print(f"[FaceAuth] Loaded {loaded} face(s): {list(self._authorized.keys())}")

face_auth = FaceAuth()
