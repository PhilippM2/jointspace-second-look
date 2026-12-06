
import cv2
import numpy as np
import time

cap = cv2.VideoCapture(4, cv2.CAP_V4L2)

cap.set(3, 640)
cap.set(4, 480)

time.sleep(2)

for _ in range(30):
    ret, frame = cap.read()

cap.release()

if not ret:
    print("Camera error")
    exit()

h, w = frame.shape[:2]
x, y = w // 2, h // 2

roi = frame[y-20:y+20, x-20:x+20]
hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

print("HSV median:", np.median(hsv, axis=(0, 1)))

cv2.rectangle(frame, (x-20, y-20),
              (x+20, y+20), (0, 255, 0), 2)

cv2.imwrite("/tmp/color_sample.jpg", frame)

import cv2

cap = cv2.VideoCapture(4, cv2.CAP_V4L2)
cap.set(3, 640)
cap.set(4, 480)

def mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[y, x]
        print(f"HSV: H={h}, S={s}, V={v}")

cv2.namedWindow("Color Calibration")
cv2.setMouseCallback("Color Calibration", mouse)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera error")
        break

    cv2.imshow("Color Calibration", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

