import os
import csv
import cv2
import numpy as np
import mediapipe as mp

OUT = os.path.join("data", "own_landmarks.csv")
TARGET = 150   # samples recorded per letter

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5)

def normalize(lm):
    pts = np.array([[p.x, p.y, p.z] for p in lm.landmark])
    pts = pts - pts[0]
    scale = np.max(np.abs(pts[:, :2]))
    if scale > 0:
        pts = pts / scale
    return pts.flatten()

os.makedirs("data", exist_ok=True)
new_file = not os.path.exists(OUT)
f = open(OUT, "a", newline="")
w = csv.writer(f)
if new_file:
    w.writerow(["label"] + [f"f{i}" for i in range(63)])
current, count = None, 0

cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if res.multi_hand_landmarks:
        lm = res.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
        if current and count < TARGET:
            w.writerow([current] + list(normalize(lm)))
            f.flush()
            count += 1

    msg = f"Letter: {current or '-'}  {count}/{TARGET}"
    cv2.putText(frame, msg, (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (0, 255, 0), 3)
    cv2.putText(frame, "Press a letter key | ESC = quit", (20, 460),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.imshow("Collect ASL", frame)

    k = cv2.waitKey(1) & 0xFF
    if k == 27:
        break
    elif 97 <= k <= 122:
        current, count = chr(k).upper(), 0

f.close()
cap.release()
cv2.destroyAllWindows()