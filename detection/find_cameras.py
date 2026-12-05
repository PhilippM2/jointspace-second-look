"""List which OpenCV camera indices work on this machine.

    python -m detection.find_cameras            # probe indices 0..5, print resolution
    python -m detection.find_cameras --show     # show each camera (any key = next, q = quit)
    python -m detection.find_cameras --index 4  # live view of one camera until q
    python -m detection.find_cameras --max 10

Put the index you want into configs/anomaly_detection.yaml -> cameras.<name>.source.
"""

from __future__ import annotations

import argparse
import platform

import cv2


def open_index(i: int) -> cv2.VideoCapture:
    system = platform.system()
    if system == "Windows":
        return cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if system == "Linux":
        return cv2.VideoCapture(i, cv2.CAP_V4L2)
    return cv2.VideoCapture(i)


def show_until_key(cap: cv2.VideoCapture, i: int) -> int:
    """Live preview in a topmost window until any key; returns the key code."""
    win = "find_cameras"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
    while True:
        ok, frame = cap.read()
        if ok:
            cv2.putText(frame, f"index {i}  (any key = next, q = quit)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(win, frame)
        key = cv2.waitKey(30) & 0xFF
        if key != 255:
            return key
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            return ord("q")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max", type=int, default=6, help="probe indices 0..max-1")
    ap.add_argument("--show", action="store_true", help="show each found camera until a key is pressed")
    ap.add_argument("--index", type=int, help="only show this camera index live until q")
    args = ap.parse_args()

    if args.index is not None:
        cap = open_index(args.index)
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"index {args.index}: no frames")
        print(f"index {args.index}: {frame.shape[1]}x{frame.shape[0]} – press q in the window to quit")
        show_until_key(cap, args.index)
        cap.release()
        cv2.destroyAllWindows()
        return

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
            if args.show and show_until_key(cap, i) == ord("q"):
                cap.release()
                break
        else:
            print(f"index {i}: opens but returns no frames (often an IR/depth node)")
        cap.release()
    if args.show:
        cv2.destroyAllWindows()
    print(f"\nworking indices: {found}" if found else "\nno cameras found")


if __name__ == "__main__":
    main()
