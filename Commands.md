# Handball Vision - Useful Commands

## Edit detection zones

``` bash
python scripts/edit_zones.py \
    --video data/clips/test_30s.mp4 \
    --at 5 \
    --zones data/config/zones.json \
    --reference data/config/zones_reference.jpg \
    --port 8765
```

Open:

``` text
http://localhost:8765
```

------------------------------------------------------------------------

## Generate a 30-second clip

``` bash
ffmpeg \
    -ss 00:10:00 \
    -i /data/videos/mon_match.mp4 \
    -t 30 \
    -c:v h264_nvenc \
    -preset p5 \
    -cq 18 \
    -c:a copy \
    data/clips/test_30s.mp4
```

------------------------------------------------------------------------

## Run player change detection

``` bash
python scripts/detect_changes.py \
    --video data/clips/test_30s.mp4 \
    --zones data/config/zones.json \
    --output-dir data/outputs \
    --team-1-name "ACAD" \
    --team-1-color RED \
    --team-1-zone zone_a \
    --team-2-name "Saleve" \
    --team-2-color BLUE \
    --team-2-zone zone_b \
    --model yolo11m-pose.pt \
    --tracker bytetrack.yaml \
    --device 0 \
    --imgsz 1280 \
    --quantize fp16 \
    --every 2 \
    --confirm-frames 1 \
    --conf 0.25 \
    --min-keypoint-conf 0.25 \
    --transition-timeout 5.0 \
    --track-cooldown 0.5 \
    --debug-video
```

Allowed team colors for `--team-1-color` and `--team-2-color`:

``` text
RED, BLUE, GREEN, YELLOW
```

Use: botsort.yaml if results are not good enough with bytetrack.yaml

Outputs:

``` text
data/outputs/
├── test_30s_debug.mp4
├── test_30s_transitions.csv
└── test_30s_markers.edl
```