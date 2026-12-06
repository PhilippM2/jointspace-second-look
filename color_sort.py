
import cv2

top = cv2.VideoCapture(14, cv2.CAP_V4L2)
inspect = cv2.VideoCapture(4, cv2.CAP_V4L2)

for cam in (top, inspect):
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cam.set(cv2.CAP_PROP_FPS, 15)

while True:
    ret1, frame1 = top.read()
    ret2, frame2 = inspect.read()

    if ret1:
        cv2.imshow("Top Camera", frame1)

    if ret2:
        cv2.imshow("Inspection Camera", frame2)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

top.release()
inspect.release()
cv2.destroyAllWindows()
