import pickle
from collections import Counter, deque
import cv2
import mediapipe as mp
import pandas as pd

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

cols = [f"{a}{i}" for i in range(21) for a in "xyz"]
history = deque(maxlen=10)
cap = cv2.VideoCapture(0)

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        text = "No hand"

        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            wx, wy, wz = lm.landmark[0].x, lm.landmark[0].y, lm.landmark[0].z
            row = []
            for p in lm.landmark:
                row += [p.x - wx, p.y - wy, p.z - wz]
            X = pd.DataFrame([row], columns=cols)
            history.append(model.predict(X)[0])
            text = Counter(history).most_common(1)[0][0]
        else:
            history.clear()

        cv2.putText(frame, text, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 0), 5)
        cv2.imshow("Sign Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()