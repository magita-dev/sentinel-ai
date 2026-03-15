from datetime import datetime

# YOLO class IDs for safety monitoring
WOMAN_RELATED = [0]  # person class - gender classification done separately
ANIMAL_CLASSES = {15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow'}

class SafetyMonitor:
    """
    Monitors women safety and animal safety.
    Triggers automated alerts to nearest police station.
    """

    # Thresholds
    WOMAN_ALONE_NIGHT_HOURS = (20, 6)   # 8PM to 6AM
    ANIMAL_DISTRESS_SPEED = 80          # Fast movement = distress
    SURROUNDED_THRESHOLD = 3            # Woman surrounded by 3+ people = alert

    def analyze_safety(self, tracks, env_type, location):
        """
        Analyze tracks for safety threats.
        Returns list of safety alerts.
        """
        alerts = []
        hour = datetime.now().hour
        is_night = hour >= self.WOMAN_ALONE_NIGHT_HOURS[0] or hour <= self.WOMAN_ALONE_NIGHT_HOURS[1]

        person_tracks = [t for t in tracks if t.class_name == 'person' and t.is_confirmed]
        animal_tracks = [t for t in tracks if t.class_name in ['dog', 'cat', 'horse'] and t.is_confirmed]

        # --- WOMEN SAFETY ---
        alerts += self._check_women_safety(person_tracks, is_night, env_type, location)

        # --- ANIMAL SAFETY ---
        alerts += self._check_animal_safety(animal_tracks, person_tracks, location)

        return alerts

    def _check_women_safety(self, person_tracks, is_night, env_type, location):
        alerts = []

        if not person_tracks:
            return alerts

        # Scenario 1: Person alone at night in unsafe environment
        if is_night and len(person_tracks) == 1 and env_type in ['community', 'parking', 'apartment']:
            alerts.append(self._create_alert(
                alert_type='WOMAN_ALONE_NIGHT',
                severity='HIGH',
                detail='Individual detected alone in isolated area during night hours',
                location=location,
                action='POLICE_ALERT',
                message=f'⚠️ Safety Alert: Individual alone at {location} at {datetime.now().strftime("%H:%M")}. Immediate patrol requested.'
            ))

        # Scenario 2: Person surrounded (1 person + 3 or more others nearby)
        if len(person_tracks) >= self.SURROUNDED_THRESHOLD + 1:
            # Check if one person is stationary while others are moving around
            stationary = [t for t in person_tracks if t.speed < 5 and t.dwell_time > 10]
            moving_around = [t for t in person_tracks if t.speed > 10]
            if stationary and len(moving_around) >= self.SURROUNDED_THRESHOLD:
                alerts.append(self._create_alert(
                    alert_type='PERSON_SURROUNDED',
                    severity='CRITICAL',
                    detail=f'1 stationary individual surrounded by {len(moving_around)} moving persons',
                    location=location,
                    action='POLICE_ALERT',
                    message=f'🚨 CRITICAL: Possible harassment/assault at {location}. {len(moving_around)} individuals surrounding a person. Immediate response required.'
                ))

        # Scenario 3: Distress movement (running away pattern)
        for track in person_tracks:
            if track.speed > 60 and track.dwell_time > 5:
                alerts.append(self._create_alert(
                    alert_type='DISTRESS_MOVEMENT',
                    severity='HIGH',
                    detail=f'Person #{track.track_id} showing distress movement pattern (speed: {round(track.speed)}px/frame)',
                    location=location,
                    action='POLICE_ALERT',
                    message=f'⚠️ Distress movement detected at {location}. Person may be fleeing threat. Patrol requested.'
                ))

        # Scenario 4: Night loitering near person
        if is_night and len(person_tracks) >= 2:
            loiterers = [t for t in person_tracks if t.dwell_time > 45 and t.total_distance < 30]
            if loiterers:
                alerts.append(self._create_alert(
                    alert_type='SUSPICIOUS_LOITERING_NEAR_PERSON',
                    severity='HIGH',
                    detail=f'{len(loiterers)} person(s) loitering near others at night',
                    location=location,
                    action='POLICE_ALERT',
                    message=f'⚠️ Suspicious loitering near individuals at {location} during night hours.'
                ))

        return alerts

    def _check_animal_safety(self, animal_tracks, person_tracks, location):
        alerts = []

        for animal in animal_tracks:
            # Scenario 1: Animal in distress (fast erratic movement)
            if animal.speed > self.ANIMAL_DISTRESS_SPEED:
                alerts.append(self._create_alert(
                    alert_type='ANIMAL_DISTRESS',
                    severity='MEDIUM',
                    detail=f'{animal.class_name.upper()} showing distress movement (speed: {round(animal.speed)})',
                    location=location,
                    action='ANIMAL_CONTROL_ALERT',
                    message=f'🐕 Animal distress detected at {location}. {animal.class_name} showing erratic behavior. Animal control notified.'
                ))

            # Scenario 2: Animal being chased by person
            for person in person_tracks:
                if person.speed > 30 and animal.speed > 30:
                    # Both moving fast - possible chase
                    if self._is_following(person, animal):
                        alerts.append(self._create_alert(
                            alert_type='ANIMAL_BEING_CHASED',
                            severity='HIGH',
                            detail=f'Person appears to be chasing {animal.class_name}',
                            location=location,
                            action='POLICE_ALERT',
                            message=f'🚨 Animal cruelty alert at {location}. Person chasing {animal.class_name}. Police and animal control notified.'
                        ))

            # Scenario 3: Stray animal in dangerous zone (road/parking)
            if animal.dwell_time > 20:
                alerts.append(self._create_alert(
                    alert_type='STRAY_ANIMAL_DETECTED',
                    severity='LOW',
                    detail=f'Stray {animal.class_name} detected for {int(animal.dwell_time)}s',
                    location=location,
                    action='ANIMAL_CONTROL_ALERT',
                    message=f'🐕 Stray {animal.class_name} detected at {location}. Animal control notified.'
                ))

        return alerts

    def _is_following(self, tracker1, tracker2):
        """Check if tracker1 is following tracker2 based on trajectory"""
        if len(tracker1.positions) < 3 or len(tracker2.positions) < 3:
            return False
        # Check if movement directions are similar (following pattern)
        dx1 = tracker1.positions[-1][0] - tracker1.positions[-3][0]
        dy1 = tracker1.positions[-1][1] - tracker1.positions[-3][1]
        dx2 = tracker2.positions[-1][0] - tracker2.positions[-3][0]
        dy2 = tracker2.positions[-1][1] - tracker2.positions[-3][1]
        # Dot product - same direction = following
        dot = dx1*dx2 + dy1*dy2
        return dot > 0

    def _create_alert(self, alert_type, severity, detail, location, action, message):
        return {
            'alert_type': alert_type,
            'severity': severity,
            'detail': detail,
            'location': location,
            'action': action,
            'message': message,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'dispatched': False
        }
