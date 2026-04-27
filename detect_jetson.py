import cv2, pickle
import numpy as np
import mediapipe as mp
from scipy.spatial import distance

# ── Load trained model ────────────────────────────────────────
clf    = pickle.load(open("drowsy_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl",       "rb"))

# ── MediaPipe setup ───────────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh
face_mesh    = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

RIGHT_EYE = [33,  160, 158, 133, 153, 144]
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
MOUTH     = [61,  291, 0,   17,  37,  267, 84, 314]

def get_ear(landmarks, eye_idx, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
           for i in eye_idx]
    A = distance.euclidean(pts[1], pts[5])
    B = distance.euclidean(pts[2], pts[4])
    C = distance.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)

def get_mar(landmarks, mouth_idx, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
           for i in mouth_idx]
    vert1 = distance.euclidean(pts[2], pts[3])
    vert2 = distance.euclidean(pts[4], pts[6])
    vert3 = distance.euclidean(pts[5], pts[7])
    horiz = distance.euclidean(pts[0], pts[1])
    return (vert1 + vert2 + vert3) / (3.0 * horiz)

# ── Webcam ────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

CONSEC        = 0
ALARM_THRESH  = 20
print("Running. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    color      = (180, 180, 180)
    label_text = "NO FACE"

    if results.multi_face_landmarks:
        lm  = results.multi_face_landmarks[0].landmark
        ear = (get_ear(lm, RIGHT_EYE, w, h) +
               get_ear(lm, LEFT_EYE,  w, h)) / 2.0
        mar = get_mar(lm, MOUTH, w, h)

        features = scaler.transform([[ear, mar]])
        pred     = clf.predict(features)[0]
        prob     = clf.predict_proba(features)[0][1]

        if pred == 1:
            CONSEC    += 1
            color      = (0, 0, 255)
            label_text = f"DROWSY! ({prob*100:.0f}%)"
            if CONSEC >= ALARM_THRESH:
                print("\a\a\a")
        else:
            CONSEC     = 0
            color      = (0, 200, 0)
            label_text = f"ALERT ({(1-prob)*100:.0f}%)"

        cv2.putText(frame, f"EAR: {ear:.3f}",
            (10, 85),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
        cv2.putText(frame, f"MAR: {mar:.3f}",
            (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
        cv2.putText(frame, f"Frames: {CONSEC}",
            (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        if CONSEC >= ALARM_THRESH:
            cv2.rectangle(frame, (0,0),
                (w, h), (0,0,255), 8)

    cv2.putText(frame, label_text,
        (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)

    cv2.imshow("Drowsy Driver - Jetson Nano", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()