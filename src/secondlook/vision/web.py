"""Small local web page for camera preview and drawing the ROI.

No OpenCV windows (Anomalib pulls in opencv-python-headless, which has no GUI).
Serves an MJPEG stream of the frame source, an overlay to drag a rectangle,
and saves the ROI into cell.yaml (comments kept, validated before writing).
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Second Look: camera __VIEW__</title>
<style>
body{font-family:system-ui,sans-serif;background:#0f1115;color:#e6e6e6;margin:16px}
#wrap{position:relative;display:inline-block;cursor:crosshair;user-select:none}
#cam{display:block;max-width:100%}
#box{position:absolute;border:2px solid #39d98a;background:rgba(57,217,138,.12);pointer-events:none}
code,button,input{font-size:14px} button{padding:6px 12px;margin-right:6px}
.muted{color:#8a93a6}
</style></head><body>
<h3>View <b>__VIEW__</b> <span class="muted">source __SOURCE__</span></h3>
<div id="wrap"><img id="cam" src="stream"><div id="box"></div></div>
<p>Drag on the image to draw the ROI. ROI (camera pixels): <code id="roi">-</code></p>
<p><button id="save">Save ROI to cell.yaml</button><button id="clear">Clear ROI</button>
<span id="msg" class="muted"></span></p>
<p class="muted">Numeric fallback: <code>secondlook cameras roi --view __VIEW__ --roi x,y,w,h</code></p>
<script>
const img=document.getElementById('cam'),box=document.getElementById('box'),out=document.getElementById('roi'),msg=document.getElementById('msg');
let roi=__ROI__,drag=null;
function scale(){return img.naturalWidth/img.clientWidth||1}
function draw(){ if(!roi){box.style.display='none';out.textContent='none';return}
 const s=scale();box.style.display='block';box.style.left=roi[0]/s+'px';box.style.top=roi[1]/s+'px';
 box.style.width=roi[2]/s+'px';box.style.height=roi[3]/s+'px';out.textContent=roi.join(',')}
img.addEventListener('load',draw);setInterval(draw,500);
const pos=e=>{const r=img.getBoundingClientRect(),s=scale();return[Math.max(0,Math.round((e.clientX-r.left)*s)),Math.max(0,Math.round((e.clientY-r.top)*s))]};
img.parentElement.addEventListener('mousedown',e=>{drag=pos(e);e.preventDefault()});
window.addEventListener('mousemove',e=>{if(!drag)return;const p=pos(e);
 roi=[Math.min(drag[0],p[0]),Math.min(drag[1],p[1]),Math.abs(p[0]-drag[0]),Math.abs(p[1]-drag[1])];draw()});
window.addEventListener('mouseup',()=>{drag=null});
async function post(v){const r=await fetch('roi',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({roi:v})});
 const j=await r.json();msg.textContent=r.ok?('saved: '+JSON.stringify(j.roi)):('error: '+j.detail)}
document.getElementById('save').onclick=()=>post(roi&&roi[2]>4&&roi[3]>4?roi:null);
document.getElementById('clear').onclick=()=>{roi=null;draw();post(null)};
</script></body></html>"""


class RoiBody(BaseModel):
    roi: Optional[list[int]] = None


class LatestFrame:
    """Reads the source on one thread; every HTTP client gets the newest JPEG."""

    def __init__(self, read: Callable[[], np.ndarray], fps: float = 15.0) -> None:
        self.read, self.period = read, 1.0 / fps
        self.jpeg: Optional[bytes] = None
        self.size: Optional[tuple[int, int]] = None
        self.error: Optional[str] = None
        self._stop = False
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self) -> None:
        while not self._stop:
            t = time.monotonic()
            try:
                f = self.read()
                self.size = (f.shape[1], f.shape[0])
                ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    self.jpeg, self.error = buf.tobytes(), None
            except Exception as e:  # noqa: BLE001
                self.error = str(e)
            time.sleep(max(0.0, self.period - (time.monotonic() - t)))

    def stop(self) -> None:
        self._stop = True


def make_app(view: str, source_name: str, latest: LatestFrame, get_roi: Callable[[], Optional[list[int]]],
             save_roi: Callable[[Optional[list[int]]], None]) -> FastAPI:
    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        roi = get_roi()
        return (PAGE.replace("__VIEW__", view).replace("__SOURCE__", source_name)
                .replace("__ROI__", "null" if roi is None else str(list(roi))))

    @app.get("/frame.jpg")
    def frame() -> Response:
        if latest.jpeg is None:
            raise HTTPException(503, latest.error or "no frame yet")
        return Response(latest.jpeg, media_type="image/jpeg")

    @app.get("/stream")
    def stream() -> StreamingResponse:
        def gen():
            last = None
            while True:
                j = latest.jpeg
                if j is not None and j is not last:
                    last = j
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n"
                time.sleep(0.03)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/roi")
    def roi_get() -> dict:
        return {"roi": get_roi(), "frame_size": latest.size}

    @app.post("/roi")
    def roi_post(body: RoiBody) -> dict:
        roi = body.roi
        if roi is not None:
            if len(roi) != 4 or roi[2] <= 0 or roi[3] <= 0 or min(roi) < 0:
                raise HTTPException(400, "roi must be [x, y, w, h] with w, h > 0")
            if latest.size and (roi[0] + roi[2] > latest.size[0] or roi[1] + roi[3] > latest.size[1]):
                raise HTTPException(400, f"roi exceeds the {latest.size[0]}x{latest.size[1]} frame")
        try:
            save_roi(roi)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, str(e)) from e
        return {"roi": roi}

    return app
