import cv2
import joblib
import numpy as np
import pandas as pd
import mediapipe as mp
from collections import deque, Counter

model = joblib.load("asl_model.pkl")
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)
COLS = [f"f{i}" for i in range(63)]

def normalize(lm):
    pts = np.array([[p.x, p.y, p.z] for p in lm.landmark])
    pts = pts - pts[0]
    scale = np.max(np.abs(pts[:, :2]))
    if scale > 0:
        pts = pts / scale
    return pts.flatten()

buf = deque(maxlen=10)
word = ""
cand, hold, locked = None, 0, False
HOLD_FRAMES = 20   # इतने फ़्रेम एक letter रुके तो जुड़ेगा

cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    stable = None
    if res.multi_hand_landmarks:
        lm = res.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
        probs = model.predict_proba(
            pd.DataFrame([normalize(lm)], columns=COLS))[0]
        i = int(np.argmax(probs))
        buf.append(model.classes_[i] if probs[i] > 0.6 else None)
        common, cnt = Counter(buf).most_common(1)[0]
        if common is not None and cnt >= 8:
            stable = common
    else:
        buf.clear()

    if stable is not None:
        if stable != cand:
            cand, hold, locked = stable, 0, False
        elif not locked:
            hold += 1
            if hold >= HOLD_FRAMES:
                word += stable
                locked = True
    else:
        cand, hold, locked = None, 0, False

    cv2.putText(frame, f"Letter: {cand or '-'}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    cv2.putText(frame, f"Word: {word}", (20, 460),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 0), 3)
    cv2.imshow("ASL Word", frame)

    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    elif k == ord("s"):
        word += " "
    elif k == ord("b"):
        word = word[:-1]
    elif k == ord("c"):
        word = ""

cap.release()
cv2.destroyAllWindows()