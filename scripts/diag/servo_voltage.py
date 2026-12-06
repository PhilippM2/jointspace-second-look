#!/usr/bin/env python3
"""READ-ONLY voltage diagnostic for SO-101 buses (Feetech STS3215, IDs 1-6).

Sends only READ instructions: no torque enable, no register write, no movement.
Usage: .venv-robot/bin/python scripts/diag/servo_voltage.py [PORT ...]
"""
import sys

from scservo_sdk import COMM_SUCCESS, PacketHandler, PortHandler

PORTS = {
    "follower (12 V)": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C94082129-if00",
    "leader (5 V)": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C94086751-if00",
}
BAUD = 1_000_000
ADDR = {"max_v": 14, "min_v": 15, "torque": 40, "volt": 62, "temp": 63, "status": 65}
BITS = {0: "VOLTAGE", 1: "ANGLE/SENSOR", 2: "OVERHEAT", 3: "OVERCURRENT", 5: "OVERLOAD"}


def bits(b):
    if b is None:
        return "-"
    return f"0x{b:02x} " + ("ok" if b == 0 else "+".join(BITS.get(i, f"bit{i}") for i in range(8) if b >> i & 1))


def v(x):
    return "-" if x is None else f"{x / 10:.1f}"


def scan(name, port):
    ph, pk = PortHandler(port), PacketHandler(0)
    if not ph.openPort() or not ph.setBaudRate(BAUD):
        print(f"{name}: cannot open {port}")
        return []
    rows = []
    try:
        for sid in range(1, 7):
            r, err = {}, 0
            for k, a in ADDR.items():
                val, res, e = pk.read1ByteTxRx(ph, sid, a)
                r[k] = val if res == COMM_SUCCESS else None
                if res == COMM_SUCCESS:
                    err |= e
            r["id"], r["err"] = sid, (err if any(x is not None for x in r.values()) else None)
            rows.append(r)
    finally:
        ph.closePort()
    print(f"\n{name}  {port}")
    print(f"{'ID':>2} {'V now':>6} {'V min':>6} {'V max':>6} {'temp C':>6} {'torque':>6}  {'packet error':<22} status reg 65")
    for r in rows:
        if r["volt"] is None:
            print(f"{r['id']:>2}  no answer")
            continue
        print(f"{r['id']:>2} {v(r['volt']):>6} {v(r['min_v']):>6} {v(r['max_v']):>6} {str(r['temp']):>6} "
              f"{str(r['torque']):>6}  {bits(r['err']):<22} {bits(r['status'])}")
    return rows


def diagnose(rows):
    ok = [r for r in rows if r["volt"] is not None]
    if not ok:
        return "no servo answered: check power to the bus and the USB/serial adapter"
    low = [r["id"] for r in ok if r["min_v"] is not None and r["volt"] < r["min_v"]]
    high = [r["id"] for r in ok if r["max_v"] is not None and r["volt"] > r["max_v"]]
    bad_lim = [r["id"] for r in ok if r["min_v"] is not None and r["max_v"] is not None and r["min_v"] >= r["max_v"]]
    vs = sorted(r["volt"] / 10 for r in ok)
    if bad_lim:
        return f"limits misconfigured on IDs {bad_lim} (min >= max)"
    if low:
        return f"supply too low: {vs[0]:.1f}-{vs[-1]:.1f} V measured, below the min limit on IDs {low}"
    if high:
        return f"supply too high: {vs[0]:.1f}-{vs[-1]:.1f} V measured, above the max limit on IDs {high}"
    if any((r["err"] or 0) & 1 for r in ok):
        return f"voltage {vs[0]:.1f}-{vs[-1]:.1f} V is inside the limits, but the voltage bit is still set (latched from a dip at power-up?)"
    return f"voltage {vs[0]:.1f}-{vs[-1]:.1f} V inside the limits, no voltage error"


if __name__ == "__main__":
    targets = {p: p for p in sys.argv[1:]} if len(sys.argv) > 1 else PORTS
    for name, port in targets.items():
        rows = scan(name, port)
        print("diagnosis:", diagnose(rows))
