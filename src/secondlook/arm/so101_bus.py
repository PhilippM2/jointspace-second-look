"""Talk to SO-101 servos (Feetech STS3215) byte by byte, without LeRobot.

Purpose: LEARN what LeRobot / Physical AI Studio do underneath. Every packet is
built here by hand, so you can see the protocol.

Hardware path:  laptop USB  ->  bus adapter board (USB-to-TTL, jumpers on "B")
                ->  one half-duplex serial wire  ->  servo 1 -> servo 2 -> ... -> servo 6
All servos share ONE data line, so only one device talks at a time. Each servo
answers only packets carrying its own ID.

Packet (Feetech SCS protocol, same layout as Dynamixel protocol 1.0):
    FF FF | ID | LEN | INSTR | PARAM... | CHECKSUM
    LEN      = number of params + 2   (INSTR + CHECKSUM)
    CHECKSUM = ~(ID + LEN + INSTR + sum(PARAMS)) & 0xFF
Reply ("status packet"):
    FF FF | ID | LEN | ERROR | DATA... | CHECKSUM

Register addresses below come from rustypot (the Rust driver LeRobot uses),
file src/servo/feetech/sts3215.rs.

Usage (SAFE: these commands only read, torque stays as it is):
    python so101_bus.py --port /dev/ttyACM0 scan
    python so101_bus.py --port /dev/ttyACM0 dump --id 1
    python so101_bus.py --port /dev/ttyACM0 watch          # move the arm by hand
    python so101_bus.py selftest                           # no hardware needed

Close Physical AI Studio / LeRobot first: only one program can own the port.
"""
from __future__ import annotations

import argparse
import math
import sys
import time

# ----------------------------------------------------------------------------- protocol
HEADER = b"\xff\xff"
BROADCAST_ID = 0xFE
PING, READ, WRITE, SYNC_READ, SYNC_WRITE = 0x01, 0x02, 0x03, 0x82, 0x83

RESOLUTION = 4096                 # 12-bit magnetic encoder: 4096 steps per turn
DEG_PER_STEP = 360 / RESOLUTION   # 0.0879 degrees

# name: (address, size in bytes, access, encoding)
#   encoding: "u" plain unsigned, "sm15"/"sm11"/"sm10" sign-magnitude with the
#   sign in bit 15 / 11 / 10 (Feetech's way of storing negative numbers)
REG = {
    "firmware_major": (0, 1, "r", "u"),
    "firmware_minor": (1, 1, "r", "u"),
    "model":          (3, 2, "r", "u"),
    "id":             (5, 1, "rw", "u"),     # EEPROM
    "baud_rate":      (6, 1, "rw", "u"),     # EEPROM, 0 = 1,000,000 baud
    "min_position_limit": (9, 2, "rw", "u"),
    "max_position_limit": (11, 2, "rw", "u"),
    "max_temperature_limit": (13, 1, "rw", "u"),
    "max_torque_limit": (16, 2, "rw", "u"),
    "p_coefficient":  (21, 1, "rw", "u"),    # inner position loop gains
    "d_coefficient":  (22, 1, "rw", "u"),
    "i_coefficient":  (23, 1, "rw", "u"),
    "protection_current": (28, 2, "rw", "u"),
    "homing_offset":  (31, 2, "rw", "sm11"), # written by calibration
    "operating_mode": (33, 1, "rw", "u"),    # 0 position, 1 velocity, 2 pwm, 3 step
    "overload_torque": (36, 1, "rw", "u"),
    "torque_enable":  (40, 1, "rw", "u"),    # RAM
    "acceleration":   (41, 1, "rw", "u"),
    "goal_position":  (42, 2, "rw", "sm15"),
    "goal_speed":     (46, 2, "rw", "sm15"),
    "torque_limit":   (48, 2, "rw", "u"),
    "lock":           (55, 1, "rw", "u"),    # 1 = EEPROM write-protected
    "present_position": (56, 2, "r", "sm15"),
    "present_speed":  (58, 2, "r", "sm15"),
    "present_load":   (60, 2, "r", "sm10"),
    "present_voltage": (62, 1, "r", "u"),    # units of 0.1 V
    "present_temperature": (63, 1, "r", "u"),  # degrees C
    "status":         (65, 1, "r", "u"),
    "moving":         (66, 1, "r", "u"),
    "present_current": (69, 2, "r", "u"),
}

STATUS_ERRORS = {0: "voltage", 1: "sensor", 2: "temperature", 3: "current", 5: "overload"}
SO101_JOINTS = {1: "shoulder_pan", 2: "shoulder_lift", 3: "elbow_flex",
                4: "wrist_flex", 5: "wrist_roll", 6: "gripper"}


def checksum(body: bytes) -> int:
    """body = ID, LEN, INSTR/ERROR, params...  ->  one byte."""
    return (~sum(body)) & 0xFF


def make_packet(servo_id: int, instr: int, params: bytes = b"") -> bytes:
    body = bytes([servo_id, len(params) + 2, instr]) + params
    return HEADER + body + bytes([checksum(body)])


def ping_packet(servo_id: int) -> bytes:
    return make_packet(servo_id, PING)


def read_packet(servo_id: int, addr: int, size: int) -> bytes:
    return make_packet(servo_id, READ, bytes([addr, size]))


def write_packet(servo_id: int, addr: int, data: bytes) -> bytes:
    return make_packet(servo_id, WRITE, bytes([addr]) + data)


def sync_read_packet(ids: list[int], addr: int, size: int) -> bytes:
    """One request, every listed servo answers in turn: how LeRobot reads 6 joints fast."""
    return make_packet(BROADCAST_ID, SYNC_READ, bytes([addr, size, *ids]))


def sync_write_packet(addr: int, items: dict[int, bytes]) -> bytes:
    """One packet sets the same register on many servos (no replies): moving all joints at once."""
    size = len(next(iter(items.values())))
    params = bytes([addr, size]) + b"".join(bytes([i]) + d for i, d in items.items())
    return make_packet(BROADCAST_ID, SYNC_WRITE, params)


# ----------------------------------------------------------------------------- encodings
def to_bytes(value: int, size: int) -> bytes:
    return value.to_bytes(size, "little")   # Feetech: low byte first


def from_bytes(data: bytes) -> int:
    return int.from_bytes(data, "little")


def decode_sm(raw: int, sign_bit: int) -> int:
    """Sign-magnitude: bit `sign_bit` is the sign, the bits below are the size."""
    mag = raw & ((1 << sign_bit) - 1)
    return -mag if raw & (1 << sign_bit) else mag


def encode_sm(value: int, sign_bit: int) -> int:
    mag = abs(value)
    if mag >= (1 << sign_bit):
        raise ValueError(f"{value} does not fit in {sign_bit} magnitude bits")
    return mag | (1 << sign_bit) if value < 0 else mag


def decode(name: str, data: bytes) -> int:
    enc = REG[name][3]
    raw = from_bytes(data)
    return decode_sm(raw, int(enc[2:])) if enc.startswith("sm") else raw


def parse_status(buf: bytes, expect_id: int) -> tuple[int, bytes]:
    """Return (error_byte, data). Raises on a broken packet."""
    i = buf.find(HEADER)
    if i < 0 or len(buf) < i + 6:
        raise IOError(f"no reply from ID {expect_id}")
    sid, length = buf[i + 2], buf[i + 3]
    end = i + 4 + length
    if len(buf) < end:
        raise IOError(f"short reply from ID {expect_id}")
    body = buf[i + 2:end - 1]
    if sid != expect_id:
        raise IOError(f"reply from ID {sid}, expected {expect_id}")
    if checksum(body) != buf[end - 1]:
        raise IOError(f"bad checksum from ID {sid}")
    return body[2], bytes(body[3:])


def describe_error(err: int) -> str:
    bad = [name for bit, name in STATUS_ERRORS.items() if err & (1 << bit)]
    return ",".join(bad) if bad else "ok"


# ----------------------------------------------------------------------------- bus
class Bus:
    def __init__(self, port: str, baud: int = 1_000_000, timeout: float = 0.02) -> None:
        import serial  # pip install pyserial
        self.ser = serial.Serial(port, baud, timeout=timeout)

    def _txrx(self, pkt: bytes, expect_id: int, reply_len: int) -> tuple[int, bytes]:
        self.ser.reset_input_buffer()
        self.ser.write(pkt)
        buf = self.ser.read(reply_len)
        return parse_status(buf, expect_id)

    def ping(self, sid: int) -> bool:
        try:
            self._txrx(ping_packet(sid), sid, 6)
            return True
        except IOError:
            return False

    def read(self, sid: int, name: str) -> int:
        addr, size, _, _ = REG[name]
        err, data = self._txrx(read_packet(sid, addr, size), sid, 6 + size)
        if err:
            print(f"  ! ID {sid} reports: {describe_error(err)}", file=sys.stderr)
        return decode(name, data)

    def close(self) -> None:
        self.ser.close()


# ----------------------------------------------------------------------------- commands
def cmd_scan(bus: Bus) -> None:
    found = [i for i in range(0, 0xFD) if bus.ping(i)]
    if not found:
        print("No servo answered. Check: power supply on, USB cable, jumpers on B, baud rate.")
    for sid in found:
        model = bus.read(sid, "model")
        volt = bus.read(sid, "present_voltage") / 10
        print(f"ID {sid:3d} ({SO101_JOINTS.get(sid, '?'):13s}) model {model}  supply {volt:.1f} V")


def cmd_dump(bus: Bus, sid: int) -> None:
    for name, (addr, size, acc, _) in REG.items():
        try:
            print(f"{addr:3d} {name:24s} {acc:2s} = {bus.read(sid, name)}")
        except IOError as e:
            print(f"{addr:3d} {name:24s} {acc:2s} : {e}")


def cmd_watch(bus: Bus, ids: list[int]) -> None:
    print("Move the arm by hand (torque off). Ctrl+C to stop.")
    try:
        while True:
            row = []
            for sid in ids:
                pos = bus.read(sid, "present_position")
                load = bus.read(sid, "present_load")
                temp = bus.read(sid, "present_temperature")
                row.append(f"{SO101_JOINTS[sid][:8]:>8}: {pos:5d} st {pos * DEG_PER_STEP:7.1f}° "
                           f"load {load:5d} {temp}°C")
            print(" | ".join(row), end="\r", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()


def selftest() -> None:
    """Check our packet builder against rustypot's own unit-test vectors."""
    vectors = [
        (ping_packet(1), "FF FF 01 02 01 FB"),
        (read_packet(1, 0x2B, 1), "FF FF 01 04 02 2B 01 CC"),
        (write_packet(0xFE, 0x03, b"\x01"), "FF FF FE 04 03 03 01 F6"),
        (sync_read_packet([0x0B, 0x0C], 0x1E, 0x02), "FF FF FE 06 82 1E 02 0B 0C 42"),
        (sync_write_packet(0x1E, {0x0B: b"\x00\x00", 0x0C: b"\x0A\x14"}),
         "FF FF FE 0A 83 1E 02 0B 00 00 0C 0A 14 1F"),
    ]
    for pkt, want in vectors:
        got = pkt.hex(" ").upper()
        assert got == want, f"{got} != {want}"
        print(f"ok  {got}")
    # status packet round trip
    err, data = parse_status(bytes.fromhex("FFFF0102 00FC"), 1)
    assert err == 0 and data == b""
    # sign-magnitude
    assert decode_sm(encode_sm(-100, 15), 15) == -100 and decode_sm(0x8064, 15) == -100
    assert encode_sm(-1, 11) == 0x801
    # a fake present_position reply: 2048 steps (= 180 degrees, middle of the turn)
    body = bytes([1, 4, 0]) + to_bytes(2048, 2)
    err, data = parse_status(HEADER + body + bytes([checksum(body)]), 1)
    assert decode("present_position", data) == 2048
    print("all protocol checks passed")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["scan", "dump", "watch", "selftest"])
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--baud", type=int, default=1_000_000)
    p.add_argument("--id", type=int, default=1)
    a = p.parse_args()
    if a.command == "selftest":
        selftest()
        return
    try:
        bus = Bus(a.port, a.baud)
    except Exception as e:  # serial.SerialException, kept generic so pyserial stays optional
        import glob
        ports = glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")
        sys.exit(f"Cannot open {a.port}: {e}\n"
                 f"Serial ports present now: {ports or 'none (no arm board plugged in)'}\n"
                 "Plug in the board's USB cable and its power supply, then retry with --port.")
    try:
        if a.command == "scan":
            cmd_scan(bus)
        elif a.command == "dump":
            cmd_dump(bus, a.id)
        else:
            cmd_watch(bus, [i for i in SO101_JOINTS if bus.ping(i)])
    finally:
        bus.close()


if __name__ == "__main__":
    main()
