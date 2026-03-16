import cv2
import numpy as np
import re
from datetime import datetime

try:
    import easyocr
    ocr_reader = easyocr.Reader(['en'], verbose=False)
    OCR_AVAILABLE = True
    print("✅ EasyOCR loaded for ANPR")
except Exception as e:
    OCR_AVAILABLE = False
    print(f"⚠️ EasyOCR not available: {e}")

# Watchlist of flagged plates (demo)
WATCHLIST = {'MH12AB1234', 'KA01XY9999', 'TN09ZZ0001', 'DL3CAF0001'}

class ANPRSystem:
    def __init__(self):
        self.plate_log = {}  # plate -> {first_seen, last_seen, count}

    def detect_plates(self, frame):
        """
        Detect and read number plates from frame.
        Returns list of detected plates with metadata.
        """
        if not OCR_AVAILABLE:
            return []

        plates = []

        # Step 1: Find plate regions using image processing
        plate_regions = self._find_plate_regions(frame)

        for (x, y, w, h) in plate_regions:
            roi = frame[y:y+h, x:x+w]
            plate_text = self._read_plate(roi)

            if plate_text:
                is_watchlisted = plate_text in WATCHLIST
                self._log_plate(plate_text)

                plates.append({
                    'text': plate_text,
                    'bbox': (x, y, w, h),
                    'watchlisted': is_watchlisted,
                    'timestamp': datetime.now().strftime('%H:%M:%S'),
                    'confidence': 'HIGH' if len(plate_text) >= 6 else 'LOW'
                })

                # Draw on frame
                color = (0, 0, 255) if is_watchlisted else (0, 255, 0)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                label = f"PLATE: {plate_text}"
                if is_watchlisted:
                    label += " ⚠ WATCHLIST"
                cv2.putText(frame, label, (x, y - 8),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return plates

    def _find_plate_regions(self, frame):
        """Find potential number plate regions using OpenCV"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.bilateralFilter(gray, 11, 17, 17)
        edges = cv2.Canny(blur, 30, 200)

        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

        plate_regions = []
        h_frame, w_frame = frame.shape[:2]

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / float(h)

            # Number plates typically have aspect ratio 2:1 to 5:1
            if 2.0 <= aspect_ratio <= 6.0 and w > 80 and h > 20:
                # Avoid regions that are too large (whole frame)
                if w < w_frame * 0.8 and h < h_frame * 0.3:
                    plate_regions.append((x, y, w, h))

        return plate_regions[:3]  # max 3 plates per frame

    def _read_plate(self, roi):
        """Use EasyOCR to read text from plate region"""
        try:
            # Preprocess for better OCR
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

            results = ocr_reader.readtext(gray, detail=0, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')

            if results:
                text = ''.join(results).upper().replace(' ', '')
                # Validate plate format (at least 4 alphanumeric chars)
                if len(text) >= 4 and re.search(r'[A-Z0-9]{4,}', text):
                    return text[:10]  # max 10 chars
        except Exception:
            pass
        return None

    def _log_plate(self, plate_text):
        now = datetime.now()
        if plate_text in self.plate_log:
            self.plate_log[plate_text]['last_seen'] = now
            self.plate_log[plate_text]['count'] += 1
        else:
            self.plate_log[plate_text] = {
                'first_seen': now,
                'last_seen': now,
                'count': 1
            }

    def get_plate_log(self, limit=20):
        return [
            {
                'plate': k,
                'first_seen': v['first_seen'].strftime('%H:%M:%S'),
                'last_seen': v['last_seen'].strftime('%H:%M:%S'),
                'count': v['count'],
                'watchlisted': k in WATCHLIST
            }
            for k, v in sorted(self.plate_log.items(),
                               key=lambda x: x[1]['last_seen'], reverse=True)
        ][:limit]

# Global instance
anpr = ANPRSystem()
