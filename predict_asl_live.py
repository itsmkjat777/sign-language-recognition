import cv2
import joblib
import numpy as np
import pandas as pd
import mediapipe as mp

FLIP = False   # अगर letters उल्टे/गलत आएँ तो True करके देखना

model = joblib.load("asl_model.pkl")
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False, max_num_hands=1,
    min_detection_confidence=0.5, min_tracking_confidence=0.5
)
COLS = [f"f{i}" for i in range(63)]

def normalize(lm):
    pts = np.array([[p.x, p.y, p.z] for p in lm.landmark])
    pts = pts - pts[0]
    scale = np.max(np.abs(pts[:, :2]))
    if scale > 0:
        pts = pts / scale
    return pts.flatten()

cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if FLIP:
        frame = cv2.flip(frame, 1)
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if res.multi_hand_landmarks:
        lm = res.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
        feats = pd.DataFrame([normalize(lm)], columns=COLS)
        probs = model.predict_proba(feats)[0]
        i = int(np.argmax(probs))
        text = f"{model.classes_[i]}  {probs[i]*100:.0f}%"
        cv2.putText(frame, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    2, (0, 255, 0), 3)
    cv2.imshow("ASL Live", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()