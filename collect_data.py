import csv
import os
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

os.makedirs("data", exist_ok=True)
FILE = "data/landmarks.csv"

if not os.path.exists(FILE):
    with open(FILE, "w", newline="") as f:
        header = ["label"] + [f"{a}{i}" for i in range(21) for a in "xyz"]
        csv.writer(f).writerow(header)

cap = cv2.VideoCapture(0)
current_label = None
count = 0

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

            if current_label:
                # wrist ko origin maan kar normalize karo
                wx, wy, wz = lm.landmark[0].x, lm.landmark[0].y, lm.landmark[0].z
                row = [current_label]
                for p in lm.landmark:
                    row += [p.x - wx, p.y - wy, p.z - wz]
                with open(FILE, "a", newline="") as f:
                    csv.writer(f).writerow(row)
                count += 1

        status = f"Letter: {current_label}  Saved: {count}" if current_label else "Press a letter key (a-z) to record, SPACE to pause, q to quit"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Collect Data", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == 32:  # SPACE
            current_label = None
        elif ord("a") <= key <= ord("z"):
            current_label = chr(key).upper()
            count = 0

cap.release()
cv2.destroyAllWindows()