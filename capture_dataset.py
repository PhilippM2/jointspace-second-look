
import cv2
import time
from pathlib import Path

folder = Path("dataset/raw")
folder.mkdir(parents=True, exist_ok=True)

top = cv2.VideoCapture(14, cv2.CAP_V4L2)
inspect = cv2.VideoCapture(4, cv2.CAP_V4L2)

for cam in (top, inspect):
    cam.set(3, 640)
    cam.set(4, 480)

if not top.isOpened() or not inspect.isOpened():
    print("Camera connection error")
    top.release()
    inspect.release()
    exit(1)

time.sleep(2)

try:
    for i in range(100):
        ret1, frame1 = top.read()
        ret2, frame2 = inspect.read()

        stamp = time.time_ns()

        if ret1:
            cv2.imwrite(str(folder / f"top_{stamp}.jpg"), frame1)

        if ret2:
            cv2.imwrite(str(folder / f"inspect_{stamp}.jpg"), frame2)

        print(f"Capture {i+1}/100")
        time.sleep(2)

finally:
    top.release()
    inspect.release()

print("DATASET CAPTURE COMPLETE")

