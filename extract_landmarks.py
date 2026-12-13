import os
import csv
import cv2
import numpy as np
import mediapipe as mp

DATASET = r"C:\asl_dataset"
PER_LETTER = 500  
EXTRA = {"M": 3000, "N": 3000}        # पहले 500, बाद में बढ़ा सकते हो
OUT = os.path.join("data", "asl_landmarks.csv")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def find_train(root):
    # वो फ़ोल्डर ढूँढता है जिसके अंदर A, B, C... हों
    for dp, dn, _ in os.walk(root):
        if "A" in dn and "B" in dn:
            return dp
    return None

def normalize(lm):
    pts = np.array([[p.x, p.y, p.z] for p in lm.landmark])
    pts = pts - pts[0]                      # wrist को origin बनाओ
    scale = np.max(np.abs(pts[:, :2]))      # हाथ के साइज़ से scale
    if scale > 0:
        pts = pts / scale
    return pts.flatten()

train = find_train(DATASET)
if train is None:
    raise SystemExit("A, B वाले फ़ोल्डर नहीं मिले, path चेक करो")
print("Train folder:", train)

os.makedirs("data", exist_ok=True)
hands = mp.solutions.hands.Hands(
    static_image_mode=True, max_num_hands=1, min_detection_confidence=0.3
)

with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["label"] + [f"f{i}" for i in range(63)])
    for letter in LETTERS:
        folder = os.path.join(train, letter)
        files = sorted(os.listdir(folder))[:EXTRA.get(letter, PER_LETTER)]
        ok = 0
        for name in files:
            img = cv2.imread(os.path.join(folder, name))
            if img is None:
                continue
            res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if res.multi_hand_landmarks:
                w.writerow([letter] + list(normalize(res.multi_hand_landmarks[0])))
                ok += 1
        print(f"{letter}: {ok}/{len(files)} में हाथ मिला")

print("Done ->", OUT)