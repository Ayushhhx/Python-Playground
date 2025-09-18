# pip install opencv-python mediapipe

import cv2
import mediapipe as mp
import numpy as np

# Mediapipe hand setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Color palette (BGR format for OpenCV)
colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (0, 0, 0)]  
color_names = ["Red", "Green", "Blue", "Yellow", "Eraser"]
current_color = colors[0]

# Canvas
canvas = None
prev_x, prev_y = 0, 0

# Webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), np.uint8)

    # Draw color palette
    for i, color in enumerate(colors):
        cv2.rectangle(frame, (i*100, 0), ((i+1)*100, 100), color, -1)
        cv2.putText(frame, color_names[i], (i*100+10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = []
            for lm in hand_landmarks.landmark:
                cx, cy = int(lm.x * w), int(lm.y * h)
                landmarks.append((cx, cy))

            # Index fingertip
            x, y = landmarks[8]
            cv2.circle(frame, (x, y), 10, (255, 255, 255), -1)

            # Color selection if finger is in palette area
            if y < 100:
                selected = x // 100
                if selected < len(colors):
                    current_color = colors[selected]
                prev_x, prev_y = 0, 0  # Reset drawing position
            else:
                # Draw on canvas
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = x, y
                else:
                    thickness = 15 if current_color != (0,0,0) else 50  # Bigger eraser
                    cv2.line(canvas, (prev_x, prev_y), (x, y), current_color, thickness)
                    prev_x, prev_y = x, y

    else:
        prev_x, prev_y = 0, 0

    # Merge canvas and webcam feed
    frame = cv2.add(frame, canvas)

    cv2.imshow("Air Canvas", frame)
    cv2.imshow("Drawing", canvas)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    elif key == ord('c'):  # Clear canvas
        canvas = np.zeros((h, w, 3), np.uint8)

cap.release()
cv2.destroyAllWindows()
