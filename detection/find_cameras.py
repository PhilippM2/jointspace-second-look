"""List which OpenCV camera indices work on this machine.

    python -m detection.find_cameras            # probe indices 0..5, print resolution
    python -m detection.find_cameras --show     # also show each camera for 2 s
    python -m detection.find_cameras --max 10

Put the index you want into configs/anomaly_detection.yaml -> cameras.<name>.source.
"""

from __future__ import annotations

import argparse
import platform
import time

import cv2


def open_index(i: int) -> cv2.VideoCapture:
    system = platform.system()
    if system == "Windows":
        return cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if system == "Linux":
        return cv2.VideoCapture(i, cv2.CAP_V4L2)
    return cv2.VideoCapture(i)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max", type=int, default=6, help="probe indices 0..max-1")
    ap.add_argument("--show", action="store_true", help="show a live preview of each found camera")
    args = ap.parse_args()

    found = []
    for i in range(args.max):
        cap = open_index(i)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = cap.read()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            print(f"index {i}: OK  {w}x{h}  backend={cap.getBackendName()}")
            found.append(i)
            if args.show:
                t0 = time.time()
                while time.time() - t0 < 2.0:
                    ok, frame = cap.read()
                    if ok:
                        cv2.putText(frame, f"index {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                        cv2.imshow("find_cameras", frame)
                    cv2.waitKey(1)
        else:
            print(f"index {i}: opens but returns no frames (often an IR/depth node)")
        cap.release()
    if args.show:
        cv2.destroyAllWindows()
    print(f"\nworking indices: {found}" if found else "\nno cameras found")


if __name__ == "__main__":
    main()
