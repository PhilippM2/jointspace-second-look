# Troubleshooting

## Serial port missing
- **Symptom:** doctor reports `serial port ... missing`, or `ConnectionError: Failed to open serial port`.
- **Check:** `ls -l /dev/serial/by-id/ /dev/ttyACM*`. The adapter needs both its USB cable and its 5 V/12 V power supply. Jumpers on the bus board go on "B".
- **Fix:** set `arm.serial_port` to the `/dev/serial/by-id/...` path, which stays stable across replugging. Use `python -m secondlook.arm.so101_bus scan --port <port>` (read-only) to confirm servos 1–6 answer, and close Studio first: only one program may own the port.

## Permission errors
- **`Permission denied: /dev/ttyACM0` or `/dev/video2`:** the user is not in `dialout` or `video`. The fix needs sudo, so ask first: `sudo usermod -aG dialout,video,render $USER`, then log out and in.
- **`Permission denied: /dev/accel/accel0` (NPU) or `/dev/dri/renderD*`:** add the `render` group, as above.
- **RAPL `energy_uj` permission denied:** energy stays "not measured". Making it readable (`sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj`, until reboot) needs approval.

## Camera busy
- **Symptom:** `cannot open /dev/... (busy?)`, or `[Errno 16] Device or resource busy`.
- **Cause:** a device can only be opened once. The robot loop (or Studio, or a running `cameras preview`) already holds it.
- **Fix:** stop the other program (`fuser /dev/videoN` shows who holds it). While the robot loop runs, look at its frames on the dashboard instead of opening the camera again.

## Controls not locking
- **Symptom:** `cameras lock` prints `BAD name = x (read back y)`, or a run logs "controls not applied as stored".
- **Cause:** some UVC cameras accept exposure only in manual mode, or reset it when streaming starts. The RealSense D415 colour node uses older names (`exposure_auto`, `exposure_absolute`), which we handle.
- **Fix:** run `cameras lock` while nothing streams, then start the loop (controls are re-applied after the first frame). Pass explicit values: `--exposure 200 --gain 32 --white-balance 4600`. A control the camera lacks is reported as `--` and skipped. That is fine.

## NPU compile failure
- **Symptom:** doctor `compile+warm` fails on NPU, or the benchmark row says `FAILED`.
- **Checks:**
  - The model must be static `1×3×256×256`. The inspector reshapes it, so a failure here usually means an unsupported operation or the driver.
  - `ls /dev/accel/accel0` and the render group.
  - The first NPU compile takes many seconds. The compiled-model cache (`.ov_cache/`) makes the next one fast.
- **Fix:** keep that view on GPU or CPU; the benchmark tells which is better anyway. INT8 sometimes compiles where FP16 fails, and the other way round: try `precision: INT8` or `FP16`.

## Shared-camera failure (Studio export)
- **Symptom:** the policy runtime hangs or fails connecting cameras. The physicalai log mentions `SharedCamera`, iceoryx2, the publisher, or `turbojpeg`.
- **Cause:** Studio exports wrap cameras in `SharedCamera`, a publisher subprocess. On the dev laptop the publisher failed with MJPEG because the system `libturbojpeg` is missing.
- **Fix:** we already unwrap `SharedCamera` to the inner camera (`arm/policy.py`). If a camera still fails:
  - Set `pixel_format: yuyv` (or `backend_options: {pixel_format: yuyv}` in `runtime.yaml`).
  - Install `libturbojpeg` (sudo; ask first).
  - Check the device is not open elsewhere.

## Arm sagging or overheating
- **Symptom:** the shoulder or elbow drops under load. The dashboard twin shows the predicted gravity torque near or above 60% of stall, or the temperature climbs past ~55 °C.
- **Fix:**
  - Keep waiting poses folded (`home`, low `inspect`).
  - Shorten holds at stretched poses.
  - Never leave the arm extended between bricks.
  - `secondlook relax` at breaks.
  - If a servo shows the overload or temperature error bits (`so101_bus.py dump --id N`), power-cycle and let it cool.

## Watchdog aborts
- **"tracking error on X ... blocked or collided?":** something stopped a joint, or the arm sags under gravity. Check the path is clear and the torque is on. Raise `arm.safety.tracking_error_max` only after checking the arm.
- **"stage ... exceeded its timeout":** raise `arm.safety.stage_timeout_s` if the moves are legitimately slow (first runs at 30%).

## Policy never reaching the camera
- **Symptom:** `eval policy` or `run --pick policy` logs "policy did not present a brick within N s".
- **Checks:**
  - The side view's presence check: is the empty-scene reference current? Lighting changes break it, so recapture `empty` and rerun `inspect calibrate`.
  - `pick.present_seen_s` may be too long.
  - The policy may not be trained on this camera placement: check the camera names match the export (`views[side].frame_source: runtime:<name>`).
- **Fallback:** `--pick scripted`. It always works with the brick on the marked spot.

## Other
- **pytest fails to load `launch_testing`, or there are odd import errors:** run `unset PYTHONPATH`. ROS was sourced.
- **Port in use (`Address already in use`):** change `dashboard.port` or `transport.events`. The dev laptop uses 8050 for the dashboard because 8000 and 8080 were taken.
- **`installer REFUSING`:** pip would change an installed package. Do not force it. Ask a mentor which version the Intel stack needs.
