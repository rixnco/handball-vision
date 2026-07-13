#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

from handball.timecode import parse_time_to_seconds

ZONE_KEYS = (
    "zone_a.waiting",
    "zone_a.crossing",
    "zone_b.waiting",
    "zone_b.crossing",
)

ZONE_STYLE = {
    "zone_a.waiting": {"label": "Zone A — waiting", "stroke": "#b3261e", "fill": "#b3261e33"},
    "zone_a.crossing": {"label": "Zone A — crossing", "stroke": "#ff6259", "fill": "#ff625933"},
    "zone_b.waiting": {"label": "Zone B — waiting", "stroke": "#1558b0", "fill": "#1558b033"},
    "zone_b.crossing": {"label": "Zone B — crossing", "stroke": "#55a7ff", "fill": "#55a7ff33"},
}

LEGACY_SIDE_NAME_MAP = {
    "team_a": "zone_a",
    "team_b": "zone_b",
}


class EditorError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Web editor for the four handball substitution zones."
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument(
        "--at",
        type=parse_time_to_seconds,
        default=0.0,
        metavar="TIME",
        help=(
            "Frame extraction time. Accepted formats: seconds (90), "
            "MM:SS (01:30), or HH:MM:SS.sss (00:01:30.5)."
        ),
    )
    parser.add_argument("--zones", type=Path, default=Path("data/config/zones.json"))
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("data/config/zones_reference.jpg"),
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--crop-padding", type=int, default=160)
    return parser.parse_args()


def read_video_frame(video_path: Path, at_seconds: float) -> np.ndarray:
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if at_seconds < 0:
        raise ValueError("--at must be greater than or equal to zero.")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise EditorError(f"Unable to open video: {video_path}")

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0:
            raise EditorError("Invalid video frame rate.")

        duration = frame_count / fps if frame_count > 0 else None
        if duration is not None and at_seconds > duration:
            raise ValueError(
                f"Requested position {at_seconds:.2f}s exceeds video duration {duration:.2f}s."
            )

        capture.set(cv2.CAP_PROP_POS_MSEC, at_seconds * 1000.0)
        ok, frame = capture.read()
        if not ok or frame is None:
            raise EditorError(f"Unable to read frame at {at_seconds:.2f}s.")
        return frame
    finally:
        capture.release()


def encode_jpeg(frame: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise EditorError("Unable to encode reference image.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def default_config(width: int, height: int, crop_padding: int) -> dict[str, Any]:
    return {
        "image": {"width": width, "height": height},
        "sides": [
            {
                "name": "zone_a",
                "crop_padding": crop_padding,
                "zones": {"waiting": [], "crossing": []},
            },
            {
                "name": "zone_b",
                "crop_padding": crop_padding,
                "zones": {"waiting": [], "crossing": []},
            },
        ],
    }


def load_existing_config(
    path: Path,
    width: int,
    height: int,
    crop_padding: int,
) -> dict[str, Any]:
    if not path.exists():
        return default_config(width, height, crop_padding)

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc

    raw_sides = data.get("sides")
    if isinstance(raw_sides, list):
        sides = raw_sides
    else:
        legacy_teams = data.get("teams")
        if not isinstance(legacy_teams, list):
            raise ValueError(f"File {path} does not contain a 'sides' or legacy 'teams' list.")
        sides = legacy_teams

    normalized = default_config(width, height, crop_padding)
    by_name = {
        LEGACY_SIDE_NAME_MAP.get(side.get("name"), side.get("name")): side
        for side in sides
        if isinstance(side, dict)
    }

    for target in normalized["sides"]:
        source = by_name.get(target["name"])
        if not isinstance(source, dict):
            continue
        target["crop_padding"] = int(source.get("crop_padding", crop_padding))
        source_zones = source.get("zones", {})
        if isinstance(source_zones, dict):
            for kind in ("waiting", "crossing"):
                points = source_zones.get(kind, [])
                if isinstance(points, list):
                    target["zones"][kind] = points

    return normalized


def validate_polygon(raw: Any, width: int, height: int) -> list[list[int]]:
    if not isinstance(raw, list) or len(raw) < 3:
        raise ValueError("Each zone must contain at least three vertices.")

    polygon: list[list[int]] = []
    for point in raw:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("Each vertex must use the [x, y] format.")
        x = int(round(float(point[0])))
        y = int(round(float(point[1])))
        if not 0 <= x < width or not 0 <= y < height:
            raise ValueError(f"Vertex outside image bounds: [{x}, {y}].")
        polygon.append([x, y])
    return polygon


def normalize_saved_payload(
    payload: dict[str, Any],
    width: int,
    height: int,
) -> dict[str, Any]:
    sides = payload.get("sides")
    if not isinstance(sides, list) or len(sides) != 2:
        raise ValueError("The document must contain exactly two zone sides.")

    expected = {"zone_a", "zone_b"}
    normalized_sides: list[dict[str, Any]] = []
    seen: set[str] = set()

    for raw_side in sides:
        if not isinstance(raw_side, dict):
            raise ValueError("Each zone side must be an object.")
        name = str(raw_side.get("name", ""))
        if name not in expected or name in seen:
            raise ValueError(f"Invalid or duplicate zone side name: {name!r}.")
        seen.add(name)

        raw_zones = raw_side.get("zones")
        if not isinstance(raw_zones, dict):
            raise ValueError(f"Missing zones for {name}.")

        normalized_sides.append(
            {
                "name": name,
                "crop_padding": max(0, int(raw_side.get("crop_padding", 160))),
                "zones": {
                    "waiting": validate_polygon(raw_zones.get("waiting"), width, height),
                    "crossing": validate_polygon(raw_zones.get("crossing"), width, height),
                },
            }
        )

    normalized_sides.sort(key=lambda item: item["name"])
    return {
        "image": {"width": width, "height": height},
        "sides": normalized_sides,
    }


def draw_reference(frame: np.ndarray, data: dict[str, Any], output: Path) -> None:
    image = frame.copy()
    bgr = {
        "zone_a.waiting": (30, 60, 180),
        "zone_a.crossing": (90, 120, 255),
        "zone_b.waiting": (170, 80, 20),
        "zone_b.crossing": (255, 170, 80),
    }

    for side in data["sides"]:
        all_points: list[np.ndarray] = []
        for kind in ("waiting", "crossing"):
            key = f"{side['name']}.{kind}"
            points = np.asarray(side["zones"][kind], dtype=np.int32)
            all_points.append(points)
            overlay = image.copy()
            cv2.fillPoly(overlay, [points], bgr[key])
            cv2.addWeighted(overlay, 0.18, image, 0.82, 0, image)
            cv2.polylines(image, [points], True, bgr[key], 4, cv2.LINE_AA)
            x, y = map(int, points[0])
            cv2.putText(
                image,
                key,
                (x, max(35, y - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                bgr[key],
                2,
                cv2.LINE_AA,
            )

        united = np.vstack(all_points)
        x, y, w, h = cv2.boundingRect(united)
        pad = int(side["crop_padding"])
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(image.shape[1] - 1, x + w + pad)
        y2 = min(image.shape[0] - 1, y + h + pad)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 3)

    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), image):
        raise EditorError(f"Unable to write image: {output}")


HTML = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Handball zone editor</title>
<style>
:root { color-scheme: dark; font-family: system-ui, sans-serif; }
* { box-sizing: border-box; }
body { margin: 0; background: #101010; color: #eee; overflow: hidden; }
header { height: 58px; display: flex; gap: 10px; align-items: center; padding: 8px 12px; background: #202020; border-bottom: 1px solid #444; }
button, select, input { background: #303030; color: #eee; border: 1px solid #555; border-radius: 6px; padding: 8px 10px; }
button:hover { background: #3b3b3b; }
button.primary { background: #1565c0; }
label { display: flex; align-items: center; gap: 6px; }
#status { margin-left: auto; color: #bbb; font-size: 13px; white-space: nowrap; }
#viewport { position: absolute; inset: 59px 0 48px 0; overflow: hidden; background: #050505; }
canvas { position: absolute; inset: 0; }
footer { position: absolute; bottom: 0; left: 0; right: 0; height: 48px; display: flex; align-items: center; padding: 0 12px; background: #202020; border-top: 1px solid #444; color: #bbb; font-size: 13px; }
.sep { width: 1px; height: 30px; background: #555; margin: 0 4px; }
.zone-a-w { color: #d45a52; } .zone-a-p { color: #ff827a; } .zone-b-w { color: #4b87db; } .zone-b-p { color: #7dbbff; }
</style>
</head>
<body>
<header>
<label>Zone
<select id="team"><option value="zone_a">A</option><option value="zone_b">B</option></select>
</label>
<label>Sub-zone
<select id="kind"><option value="waiting">Waiting</option><option value="crossing">Crossing</option></select>
</label>
<div class="sep"></div>
<button id="undo">Undo vertex</button>
<button id="clear">Clear zone</button>
<button id="fit">Fit</button>
<button id="zoom100">100 %</button>
<div class="sep"></div>
<label><input id="showWaiting" type="checkbox" checked> waiting</label>
<label><input id="showCrossing" type="checkbox" checked> crossing</label>
<label><input id="showLabels" type="checkbox" checked> labels</label>
<label><input id="showCrops" type="checkbox" checked> crops</label>
<div class="sep"></div>
<label>Padding A <input id="paddingA" type="number" min="0" step="10" style="width:76px"></label>
<label>Padding B <input id="paddingB" type="number" min="0" step="10" style="width:76px"></label>
<button id="save" class="primary">Save</button>
<span id="status"></span>
</header>
<div id="viewport"><canvas id="canvas"></canvas></div>
<footer>
Left click: add or move · right click a vertex: delete · double-click an edge: insert · mouse wheel: zoom · Space/Shift + drag or middle button: pan · Ctrl+Z: undo · S: save
</footer>
<script>
const IMAGE_DATA = "__IMAGE_DATA__";
const IMAGE_WIDTH = __IMAGE_WIDTH__;
const IMAGE_HEIGHT = __IMAGE_HEIGHT__;
const INITIAL = __INITIAL_CONFIG__;
const STYLES = __ZONE_STYLES__;

const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const viewport = document.getElementById('viewport');
const teamSelect = document.getElementById('team');
const kindSelect = document.getElementById('kind');
const status = document.getElementById('status');
const zones = {};
for (const side of INITIAL.sides) {
    zones[side.name + '.waiting'] = (side.zones.waiting || []).map(([x,y]) => ({x,y}));
    zones[side.name + '.crossing'] = (side.zones.crossing || []).map(([x,y]) => ({x,y}));
}
document.getElementById('paddingA').value = INITIAL.sides.find(t => t.name === 'zone_a').crop_padding;
document.getElementById('paddingB').value = INITIAL.sides.find(t => t.name === 'zone_b').crop_padding;

const image = new Image(); image.src = 'data:image/jpeg;base64,' + IMAGE_DATA;
let scale = 1, offsetX = 0, offsetY = 0;
let dragging = null, hover = null, panning = false, lastMouse = null, spaceDown = false;
const history = [];

function activeKey() { return teamSelect.value + '.' + kindSelect.value; }
function visible(key) {
  return key.endsWith('.waiting') ? document.getElementById('showWaiting').checked : document.getElementById('showCrossing').checked;
}
function snapshot() { history.push(JSON.stringify(zones)); if (history.length > 100) history.shift(); }
function undo() {
  if (!history.length) return;
  const restored = JSON.parse(history.pop());
  for (const key of Object.keys(zones)) zones[key] = restored[key];
  draw();
}
function screenPoint(p) { return {x: p.x * scale + offsetX, y: p.y * scale + offsetY}; }
function imagePoint(x,y) { return {x: Math.max(0, Math.min(IMAGE_WIDTH-1, (x-offsetX)/scale)), y: Math.max(0, Math.min(IMAGE_HEIGHT-1, (y-offsetY)/scale))}; }
function eventPoint(e) { const r = canvas.getBoundingClientRect(); return {x:e.clientX-r.left, y:e.clientY-r.top}; }
function fit() { scale = Math.min(viewport.clientWidth/IMAGE_WIDTH, viewport.clientHeight/IMAGE_HEIGHT)*0.96; offsetX=(viewport.clientWidth-IMAGE_WIDTH*scale)/2; offsetY=(viewport.clientHeight-IMAGE_HEIGHT*scale)/2; draw(); }
function zoom100() { scale=1; offsetX=(viewport.clientWidth-IMAGE_WIDTH)/2; offsetY=(viewport.clientHeight-IMAGE_HEIGHT)/2; draw(); }

function nearestVertex(x,y,max=15) {
  let best=null, dBest=max;
  for (const [key,pts] of Object.entries(zones)) {
    if (!visible(key)) continue;
    pts.forEach((p,index) => { const s=screenPoint(p); const d=Math.hypot(s.x-x,s.y-y); if(d<dBest){dBest=d;best={key,index};} });
  }
  return best;
}
function distanceToSegment(px,py,a,b) {
  const vx=b.x-a.x, vy=b.y-a.y, wx=px-a.x, wy=py-a.y;
  const c2=vx*vx+vy*vy; const t=c2===0?0:Math.max(0,Math.min(1,(wx*vx+wy*vy)/c2));
  const x=a.x+t*vx, y=a.y+t*vy; return {distance:Math.hypot(px-x,py-y), t};
}
function nearestEdge(x,y,max=12) {
  const key=activeKey(), pts=zones[key]; if(pts.length<2) return null;
  let best=null,dBest=max;
  for(let i=0;i<pts.length;i++) { const a=screenPoint(pts[i]), b=screenPoint(pts[(i+1)%pts.length]); const d=distanceToSegment(x,y,a,b); if(d.distance<dBest){dBest=d.distance;best={key,index:i+1};} }
  return best;
}
function teamCrop(teamName) {
    const pts=[...zones[teamName+'.waiting'],...zones[teamName+'.crossing']]; if(!pts.length) return null;
    const pad=Number(document.getElementById(teamName==='zone_a'?'paddingA':'paddingB').value)||0;
  const xs=pts.map(p=>p.x), ys=pts.map(p=>p.y);
  return {x1:Math.max(0,Math.min(...xs)-pad), y1:Math.max(0,Math.min(...ys)-pad), x2:Math.min(IMAGE_WIDTH,Math.max(...xs)+pad), y2:Math.min(IMAGE_HEIGHT,Math.max(...ys)+pad)};
}
function drawPolygon(key) {
  if(!visible(key)) return; const pts=zones[key]; if(!pts.length) return; const style=STYLES[key];
  ctx.save(); ctx.strokeStyle=style.stroke; ctx.fillStyle=style.fill; ctx.lineWidth=key===activeKey()?4:2.5;
  ctx.beginPath(); pts.forEach((p,i)=>{const s=screenPoint(p); i?ctx.lineTo(s.x,s.y):ctx.moveTo(s.x,s.y);}); if(pts.length>=3){ctx.closePath();ctx.fill();} ctx.stroke();
  pts.forEach((p,i)=>{const s=screenPoint(p); const h=hover&&hover.key===key&&hover.index===i; ctx.beginPath();ctx.arc(s.x,s.y,h?8:6,0,Math.PI*2);ctx.fillStyle=h?'#fff':style.stroke;ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.stroke();});
  if(document.getElementById('showLabels').checked){const s=screenPoint(pts[0]);ctx.fillStyle=style.stroke;ctx.font='bold 15px sans-serif';ctx.fillText(style.label,s.x+10,s.y-10);} ctx.restore();
}
function drawCrop(teamName,color) { if(!document.getElementById('showCrops').checked) return; const c=teamCrop(teamName); if(!c)return; const a=screenPoint({x:c.x1,y:c.y1}), b=screenPoint({x:c.x2,y:c.y2}); ctx.save();ctx.strokeStyle=color;ctx.setLineDash([10,7]);ctx.lineWidth=2;ctx.strokeRect(a.x,a.y,b.x-a.x,b.y-a.y);ctx.restore(); }
function draw() {
  ctx.clearRect(0,0,canvas.width,canvas.height); ctx.drawImage(image,offsetX,offsetY,IMAGE_WIDTH*scale,IMAGE_HEIGHT*scale);
    for(const key of Object.keys(zones)) drawPolygon(key); drawCrop('zone_a','#ffd54f'); drawCrop('zone_b','#ffeb8a');
    status.textContent=`${Math.round(scale*100)} % · ${activeKey()} · A crop ${formatCrop(teamCrop('zone_a'))} · B crop ${formatCrop(teamCrop('zone_b'))}`;
}
function formatCrop(c){return c?`${Math.round(c.x2-c.x1)}×${Math.round(c.y2-c.y1)}`:'—';}
function resize(){canvas.width=viewport.clientWidth;canvas.height=viewport.clientHeight;draw();}

canvas.addEventListener('mousedown',e=>{const p=eventPoint(e); if(e.button===1||e.shiftKey||spaceDown){panning=true;lastMouse=p;return;} if(e.button!==0)return; const hit=nearestVertex(p.x,p.y); if(hit){snapshot();dragging=hit;return;} snapshot(); zones[activeKey()].push(imagePoint(p.x,p.y));draw();});
canvas.addEventListener('mousemove',e=>{const p=eventPoint(e); if(panning&&lastMouse){offsetX+=p.x-lastMouse.x;offsetY+=p.y-lastMouse.y;lastMouse=p;draw();return;} if(dragging){zones[dragging.key][dragging.index]=imagePoint(p.x,p.y);draw();return;} hover=nearestVertex(p.x,p.y);canvas.style.cursor=hover?'grab':'crosshair';draw();});
window.addEventListener('mouseup',()=>{dragging=null;panning=false;lastMouse=null;});
canvas.addEventListener('contextmenu',e=>{e.preventDefault();const p=eventPoint(e),hit=nearestVertex(p.x,p.y,18);if(hit){snapshot();zones[hit.key].splice(hit.index,1);draw();}});
canvas.addEventListener('dblclick',e=>{const p=eventPoint(e),edge=nearestEdge(p.x,p.y);if(edge){snapshot();zones[edge.key].splice(edge.index,0,imagePoint(p.x,p.y));draw();}});
canvas.addEventListener('wheel',e=>{e.preventDefault();const p=eventPoint(e),before=imagePoint(p.x,p.y),factor=e.deltaY<0?1.15:1/1.15;scale=Math.max(0.05,Math.min(8,scale*factor));offsetX=p.x-before.x*scale;offsetY=p.y-before.y*scale;draw();},{passive:false});

for(const id of ['showWaiting','showCrossing','showLabels','showCrops','paddingA','paddingB']) document.getElementById(id).addEventListener('change',draw);
teamSelect.addEventListener('change',draw);kindSelect.addEventListener('change',draw);
document.getElementById('undo').onclick=undo;
document.getElementById('clear').onclick=()=>{snapshot();zones[activeKey()]=[];draw();};
document.getElementById('fit').onclick=fit;document.getElementById('zoom100').onclick=zoom100;

async function save(){
  for(const key of Object.keys(zones)){if(zones[key].length<3){alert(`Zone ${key} must contain at least 3 vertices.`);return;}}
    const payload={sides:['zone_a','zone_b'].map(name=>({name,crop_padding:Number(document.getElementById(name==='zone_a'?'paddingA':'paddingB').value)||0,zones:{waiting:zones[name+'.waiting'].map(p=>[Math.round(p.x),Math.round(p.y)]),crossing:zones[name+'.crossing'].map(p=>[Math.round(p.x),Math.round(p.y)])}}))};
  const response=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}); const result=await response.json(); if(!response.ok){alert(result.error||'Error');return;} alert(`Saved\n${result.zones}\n${result.reference}`);
}
document.getElementById('save').onclick=save;
window.addEventListener('keydown',e=>{if(e.code==='Space'){spaceDown=true;e.preventDefault();} if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'){e.preventDefault();undo();} if(e.key.toLowerCase()==='s'&&!e.ctrlKey&&!e.metaKey){e.preventDefault();save();}});
window.addEventListener('keyup',e=>{if(e.code==='Space')spaceDown=false;});
image.onload=()=>{resize();fit();};window.addEventListener('resize',resize);
</script>
</body>
</html>"""


def create_app(args: argparse.Namespace) -> Flask:
    frame = read_video_frame(args.video, args.at)
    height, width = frame.shape[:2]
    initial = load_existing_config(args.zones, width, height, args.crop_padding)
    app = Flask(__name__)

    @app.get("/")
    def index() -> Response:
        html = (
            HTML.replace("__IMAGE_DATA__", encode_jpeg(frame))
            .replace("__IMAGE_WIDTH__", str(width))
            .replace("__IMAGE_HEIGHT__", str(height))
            .replace("__INITIAL_CONFIG__", json.dumps(initial, ensure_ascii=False))
            .replace("__ZONE_STYLES__", json.dumps(ZONE_STYLE, ensure_ascii=False))
        )
        return Response(html, mimetype="text/html")

    @app.post("/save")
    def save() -> tuple[Response, int] | Response:
        try:
            payload = request.get_json(force=True)
            if not isinstance(payload, dict):
                raise ValueError("Invalid JSON payload.")
            data = normalize_saved_payload(payload, width, height)
            args.zones.parent.mkdir(parents=True, exist_ok=True)
            args.zones.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            draw_reference(frame, data, args.reference)
            return jsonify(
                {
                    "ok": True,
                    "zones": str(args.zones),
                    "reference": str(args.reference),
                }
            )
        except (ValueError, EditorError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    return app


def main() -> int:
    args = parse_args()
    if not 1 <= args.port <= 65535:
        raise ValueError("--port must be between 1 and 65535.")
    app = create_app(args)
    print(f"Editor: http://localhost:{args.port}")
    print("Open the forwarded VS Code port in your Windows browser.")
    print("Press Ctrl+C to stop the server.")
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
