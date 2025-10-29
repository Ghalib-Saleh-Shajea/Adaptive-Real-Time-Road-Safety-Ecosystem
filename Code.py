
import os, time, json, math, argparse, subprocess
from pathlib import Path
from collections import deque, defaultdict, Counter

import cv2
import numpy as np
import requests
from ultralytics import YOLO

# ---------- YOLO11 compat hint ----------
try:
    from ultralytics.nn.modules import block as ublock
    if not hasattr(ublock, "C3k2"):
        print("[WARN] Ultralytics may be old for YOLO11. If load fails:")
        print("       python -m pip install --no-cache-dir -U ultralytics")
except Exception:
    pass

# ---------- MediaPipe FaceMesh ----------
MP_OK = True
try:
    import mediapipe as mp
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
except Exception as e:
    MP_OK = False
    print("[WARN] mediapipe not available, driver drowsiness disabled:", e)

# ---------- pygame (sound) ----------
PG_OK = True
try:
    import pygame
    pygame.mixer.init()
except Exception as e:
    PG_OK = False
    print("[WARN] pygame mixer init failed, will try 'afplay' fallback on macOS:", e)

# ---------- weights helper ----------
ASSET_URLS = [
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    "https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11n.pt",
]
def ensure_weight(path_str: str) -> str:
    p = Path(os.path.expanduser(path_str))
    if p.exists() and p.stat().st_size > 0:
        return str(p)
    if p.name == "yolo11n.pt":
        p.parent.mkdir(parents=True, exist_ok=True)
        for url in ASSET_URLS:
            try:
                print(f"[INFO] Downloading model from: {url}")
                with requests.get(url, stream=True, timeout=60) as r:
                    r.raise_for_status()
                    with open(p, "wb") as f:
                        for chunk in r.iter_content(1 << 15):
                            if chunk: f.write(chunk)
                if p.exists() and p.stat().st_size > 0:
                    print(f"[INFO] Saved model to: {p.resolve()}")
                    return str(p)
            except Exception as e:
                print(f"[WARN] Download failed from {url}: {e}")
    raise FileNotFoundError(
        f"Weight file not found: {p}\n"
        f"- If you have 'yolov11n.pt', pass it with --weights ~/Desktop/yolov11n.pt\n"
        f"- Or rename to 'yolo11n.pt' and rerun."
    )

# ---------- calibration persistence ----------
CALIB_FILE = "calib_road_ai.json"
def load_calibration():
    if os.path.exists(CALIB_FILE):
        try:
            with open(CALIB_FILE, "r") as f:
                j = json.load(f)
                if j.get("f_pixels") is not None:
                    return float(j["f_pixels"])
        except Exception:
            return None
    return None
def save_calibration(f_pixels: float):
    with open(CALIB_FILE, "w") as f:
        json.dump({"f_pixels": float(f_pixels)}, f, indent=2)
    print(f"[INFO] Saved calibration: f_pixels={f_pixels:.2f} → {CALIB_FILE}")

# ---------- FOV / focal utilities ----------
def vfov_from_hfov(hfov_deg: float, width: int, height: int) -> float:
    hfov = math.radians(hfov_deg); aspect = height / max(1, width)
    v_half = math.atan(aspect * math.tan(hfov / 2.0))
    return math.degrees(2.0 * v_half)
def f_pixels_from_vfov(vfov_deg: float, img_h: int) -> float:
    vfov = math.radians(vfov_deg)
    return (img_h / 2.0) / max(1e-6, math.tan(vfov / 2.0))
def compute_distance_m(H_real_m: float, f_px: float, h_bbox_px: float):
    if f_px is None or h_bbox_px <= 1: return None
    return (H_real_m * float(f_px)) / float(h_bbox_px)

# ---------- traffic light HSV classification ----------
HSV_RED_1   = ((0, 110, 150), (10, 255, 255))
HSV_RED_2   = ((170,110,150), (180,255,255))
HSV_YELLOW  = ((18, 80, 160), (38, 255, 255))
HSV_GREEN   = ((40, 70, 120), (85, 255, 255))
TL_COL = {"red":(0,0,210), "yellow":(0,200,200), "green":(0,180,0)}

def wb_grayworld(bgr):
    b,g,r = cv2.split(bgr.astype(np.float32))
    mb,mg,mr = b.mean()+1e-6, g.mean()+1e-6, r.mean()+1e-6
    k=(mb+mg+mr)/3.0
    b*=k/mb; g*=k/mg; r*=k/mr
    return np.clip(cv2.merge([b,g,r]),0,255).astype(np.uint8)

def enhance_for_hsv(bgr_roi):
    if bgr_roi.size==0: return bgr_roi
    H,W=bgr_roi.shape[:2]
    scale = 128 / max(16, max(H, W))
    roi = cv2.resize(bgr_roi, (int(W*scale), int(H*scale)), interpolation=cv2.INTER_CUBIC) if scale>1.0 else bgr_roi.copy()
    roi = wb_grayworld(roi)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h,s,v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
    v = clahe.apply(v)
    return cv2.cvtColor(cv2.merge([h,s,v]), cv2.COLOR_HSV2BGR)

def classify_hsv(bgr_roi):
    if bgr_roi.size==0: return "unknown", 0.0
    roi = enhance_for_hsv(bgr_roi)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    r1 = cv2.inRange(hsv, np.array(HSV_RED_1[0]), np.array(HSV_RED_1[1]))
    r2 = cv2.inRange(hsv, np.array(HSV_RED_2[0]), np.array(HSV_RED_2[1]))
    y  = cv2.inRange(hsv, np.array(HSV_YELLOW[0]), np.array(HSV_YELLOW[1]))
    g  = cv2.inRange(hsv, np.array(HSV_GREEN[0]), np.array(HSV_GREEN[1]))
    r  = cv2.bitwise_or(r1, r2)
    k  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    for m in (r,y,g):
        cv2.morphologyEx(m, cv2.MORPH_OPEN, k, m, iterations=1)
        cv2.dilate(m, k, m, iterations=1)
    nr,ny,ng = r.sum()/255, y.sum()/255, g.sum()/255
    tot = nr+ny+ng+1e-6
    probs = {"red":nr/tot, "yellow":ny/tot, "green":ng/tot}
    label = max(probs, key=probs.get); conf=float(probs[label])
    if conf < 0.55: return "unknown", conf
    return label, conf

# ---------- theme + UI ----------
UI_SCALE = 1.0
CL_COL = {
    "person": (60,160,100),
    "car":    (160,120,70),
    "bus":    (70,120,165),
    "truck":  (155,85,155)
}
VEH_SPEED_MULT = 100.0  # vehicles x100

class Theme:
    def __init__(self):
        # canvas
        self.bg=(38,40,46)
        self.cam_frame=(92,96,104)
        self.border=(92,96,104)
        self.fg=(232,232,236)
        self.sub=(168,168,176)
        self.label_bg=(60,63,69)
        # right panel (DARK BLUE-ish in BGR)
        self.panel_bg     = (64, 34, 20)
        self.panel_card   = (76, 52, 28)
        self.panel_border = (110,124,165)
        self.panel_accent = (0, 0, 255)    # red chips/active
        self.panel_fg     = (255,255,255)
        self.panel_sub    = (235,240,245)
        self.panel_muted  = (86, 96, 126)

def put_text(img, text, org, scale, color, thickness=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale*UI_SCALE, color, thickness, cv2.LINE_AA)
def text_size(text, scale=0.6, th=1):
    return cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale*UI_SCALE, th)
def ptext(img, text, org, scale, theme: Theme, bold=True, secondary=False):
    color = theme.panel_sub if secondary else theme.panel_fg
    th = 2 if bold else 1
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale*UI_SCALE, color, th, cv2.LINE_AA)

def draw_label_box(img, x, y, lines, theme: Theme):
    pad_x, pad_y = 6, 5
    s1, s2 = 0.56, 0.50
    (tw1, th1), _ = text_size(lines[0], s1, 1)
    (tw2, th2), _ = text_size(lines[1], s2, 1) if len(lines)>1 else ((0,0), None)
    w = max(tw1,tw2)+2*pad_x; h = pad_y + th1 + (4 if len(lines)>1 else 0) + (th2 if len(lines)>1 else 0) + pad_y + 8
    y0 = max(0, y - h - 4)
    cv2.rectangle(img, (x, y0), (x+w, y0+h), theme.label_bg, -1)
    cv2.rectangle(img, (x, y0), (x+w, y0+h), theme.border, 1)
    put_text(img, lines[0], (x+pad_x, y0+pad_y+th1), s1, (255,255,255), 1)
    if len(lines)>1:
        put_text(img, lines[1], (x+pad_x, y0+pad_y+th1+4+th2), s2, (235,235,240), 1)

def draw_camera_frame(canvas, cam_x, cam_y, W, H, theme: Theme):
    cv2.rectangle(canvas, (cam_x-8, cam_y-8), (cam_x+W+8, cam_y+H+8), theme.cam_frame, 2)
    cv2.rectangle(canvas, (cam_x-2, cam_y-2), (cam_x+W+2, cam_y+H+2), theme.border, 2)

def draw_panel_fill(panel, theme: Theme):
    h, w = panel.shape[:2]
    cv2.rectangle(panel, (0,0), (w, h), theme.panel_bg, -1)
def draw_panel_card(img, x, y, w, h, theme: Theme):
    cv2.rectangle(img, (x,y), (x+w,y+h), theme.panel_card, -1)
    cv2.rectangle(img, (x,y), (x+w,y+h), theme.panel_border, 1)
def draw_panel_chip(img, x, y, text, theme: Theme):
    (tw,th),_ = text_size(text, 0.52, 1); w, h = tw+16, th+16
    cv2.rectangle(img, (x,y), (x+w,y+h), theme.panel_accent, -1)
    ptext(img, text, (x+8, y+h-6), 0.52, theme, bold=True)
def draw_panel_segments(panel, x, y, w, h, labels, active_idx, theme: Theme):
    seg_w = w // len(labels)
    for i,t in enumerate(labels):
        rx = x + i*seg_w
        fill = theme.panel_accent if i==active_idx else theme.panel_card
        cv2.rectangle(panel, (rx, y), (rx+seg_w-2, y+h), fill, -1)
        cv2.rectangle(panel, (rx, y), (rx+seg_w-2, y+h), theme.panel_border, 1)
        ptext(panel, t, (rx+16, y+int(h*0.68)), 0.56, theme, bold=True)
def draw_panel_kpi(img, x, y, w, h, label, value, color, theme: Theme):
    cv2.rectangle(img, (x,y), (x+w,y+h), theme.panel_card, -1)
    cv2.rectangle(img, (x,y), (x+w,y+h), theme.panel_border, 1)
    cv2.rectangle(img, (x,y), (x+4,y+h), color, -1)
    ptext(img, label, (x+12, y+28), 0.58, theme, bold=False, secondary=True)
    ptext(img, value, (x+12, y+h-12), 0.86, theme, bold=True)
def draw_panel_table_header(img, x, y, cols, widths, theme: Theme):
    px = x
    for c,w in zip(cols, widths):
        ptext(img, c, (px+12, y), 0.58, theme, bold=True); px += w
def draw_panel_table_row(img, x, y, fields, widths, theme: Theme, zebra=False):
    px = x
    if zebra:
        cv2.rectangle(img, (x, y-20), (x+sum(widths), y+12), theme.panel_bg, -1)
        cv2.rectangle(img, (x, y-20), (x+sum(widths), y+12), theme.panel_border, 1)
    for text,w in zip(fields, widths):
        ptext(img, text, (px+12, y), 0.60, theme, bold=True); px += w
def draw_panel_progress(img, x, y, w, h, pct, fg, theme: Theme):
    pct = max(0.0, min(1.2, float(pct)))
    cv2.rectangle(img, (x,y), (x+w,y+h), theme.panel_muted, -1)
    cv2.rectangle(img, (x,y), (x+w,y+h), theme.panel_border, 1)
    if pct>0:
        cv2.rectangle(img, (x,y), (x+int(w*min(pct,1.0)), y+h), fg if pct<=1.0 else (0,0,240), -1)
def draw_divider_panel(img, x, y, w, theme: Theme):
    cv2.line(img, (x, y), (x+w, y), theme.panel_border, 1, cv2.LINE_AA)
def draw_conf_ring(img, center, r, pct, color, theme: Theme):
    cv2.circle(img, center, r, theme.panel_border, 2, cv2.LINE_AA)
    angle = int(360 * max(0.0, min(1.0, pct)))
    if angle > 0:
        cv2.ellipse(img, center, (r, r), -90, 0, angle, color, 3, cv2.LINE_AA)

# ---------- chart helpers (axes + line) ----------
def resample_to_width(values, width):
    if width <= 0: return []
    if not values: return [0]*width
    n = len(values)
    if n == width: return list(values)
    out = []
    for i in range(width):
        idx = int((i / max(1, width-1)) * (n-1))
        out.append(values[idx])
    return out

def draw_axes(panel, x, y, w, h, theme: Theme, xticks=5, yticks=4, ymin=0.0, ymax=1.0):
    cv2.rectangle(panel, (x, y), (x+w, y+h), theme.panel_border, 1)
    for i in range(yticks+1):
        yy = y + h - int(h * (i/yticks))
        cv2.line(panel, (x, yy), (x+w, yy), (90,100,130), 1, cv2.LINE_AA)
        val = ymin + (ymax - ymin) * (i/yticks)
        txt = f"{val:.0f}" if ymax>10 else f"{val:.1f}"
        ptext(panel, txt, (x-40, yy+5), 0.48, theme, bold=True, secondary=True)
    for i in range(xticks+1):
        xx = x + int(w * (i/xticks))
        cv2.line(panel, (xx, y), (xx, y+h), (90,100,130), 1, cv2.LINE_AA)
        ptext(panel, f"{i}", (xx-6, y+h+18), 0.48, theme, bold=True, secondary=True)

def draw_line_chart(panel, x, y, w, h, series, color, theme: Theme, title=None):
    draw_panel_card(panel, x, y, w, h, theme)
    if title: ptext(panel, title, (x+12, y+32), 0.64, theme, bold=True)
    draw_divider_panel(panel, x+12, y+38, w-24, theme)
    chart_x, chart_y, chart_w, chart_h = x+52, y+52, w-64, h-80
    cv2.rectangle(panel, (chart_x, chart_y), (chart_x+chart_w, chart_y+chart_h), theme.panel_bg, -1)
    s = list(series)
    ymax = max(1.0, max(s)) if s else 1.0
    draw_axes(panel, chart_x, chart_y, chart_w, chart_h, theme, xticks=6, yticks=4, ymin=0.0, ymax=ymax)
    if not s: return
    data = resample_to_width(s, chart_w)
    prev = None
    for i, v in enumerate(data):
        yy = chart_y + chart_h - int((v / ymax) * chart_h)
        if prev is not None:
            cv2.line(panel, (chart_x+i-1, prev), (chart_x+i, yy), color, 2, cv2.LINE_AA)
        prev = yy

def draw_hist(panel, x, y, w, h, values, bins, color, theme: Theme, title=None):
    draw_panel_card(panel, x, y, w, h, theme)
    if title: ptext(panel, title, (x+12, y+32), 0.64, theme, bold=True)
    draw_divider_panel(panel, x+12, y+38, w-24, theme)
    chart_x, chart_y, chart_w, chart_h = x+52, y+52, w-64, h-80
    cv2.rectangle(panel, (chart_x, chart_y), (chart_x+chart_w, chart_y+chart_h), theme.panel_bg, -1)
    if not values:
        draw_axes(panel, chart_x, chart_y, chart_w, chart_h, theme, xticks=8, yticks=4, ymin=0.0, ymax=1.0)
        return
    vmin, vmax = (min(values), max(values))
    if vmax <= vmin: vmax = vmin + 1e-3
    draw_axes(panel, chart_x, chart_y, chart_w, chart_h, theme, xticks=8, yticks=4, ymin=vmin, ymax=vmax)
    hist, edges = np.histogram(values, bins=bins, range=(vmin, vmax))
    m = max(1, hist.max())
    bin_w = max(2, chart_w // bins)
    for i in range(bins):
        v = hist[i]
        bh = int((v / m) * chart_h)
        bx = chart_x + i*bin_w
        cv2.rectangle(panel, (bx, chart_y+chart_h-bh), (bx+bin_w-2, chart_y+chart_h), color, -1)

# ---------- Animated stacked bar (Distance Bands) ----------
def draw_stacked_bar_moving(panel, x, y, w, h, segments, labels, colors, theme: Theme, title="Distance bands (recent)", phase=0.0):
    draw_panel_card(panel, x, y, w, h, theme)
    ptext(panel, title, (x+12, y+32), 0.64, theme, bold=True)
    draw_divider_panel(panel, x+12, y+38, w-24, theme)
    chart_x, chart_y, chart_w, chart_h = x+12, y+52, w-24, h-94
    total = sum(max(0, s) for s in segments)
    if total <= 0:
        ptext(panel, "No distances", (x+14, y+chart_h), 0.56, theme, bold=True, secondary=True)
        return
    cv2.rectangle(panel, (chart_x, chart_y), (chart_x+chart_w, chart_y+chart_h), theme.panel_bg, -1)
    cur_x = chart_x
    for s, col in zip(segments, colors):
        seg_w = int(chart_w * (max(0, s)/total))
        if seg_w <= 0: continue
        cv2.rectangle(panel, (cur_x, chart_y), (cur_x+seg_w, chart_y+chart_h), col, -1)
        stripe = panel.copy()
        spacing = 16
        shift = int((phase*120) % spacing)
        for dx in range(-chart_h, seg_w+chart_h, spacing):
            p1 = (cur_x + dx + shift, chart_y)
            p2 = (cur_x + dx + chart_h + shift, chart_y + chart_h)
            cv2.line(stripe, p1, p2, (255,255,255), 1, cv2.LINE_AA)
        cv2.addWeighted(stripe, 0.10, panel, 0.90, 0, panel)
        cur_x += seg_w
    cv2.rectangle(panel, (chart_x, chart_y), (chart_x+chart_w, chart_y+chart_h), theme.panel_border, 1)
    draw_axes(panel, chart_x, chart_y, chart_w, chart_h, theme, xticks=6, yticks=4, ymin=0, ymax=max(1, total))
    lx, ly = x+14, y+chart_h+66
    for lab, s, col in zip(labels, segments, colors):
        cv2.rectangle(panel, (lx, ly-12), (lx+22, ly+8), col, -1)
        ptext(panel, f"{lab}: {int(s)}", (lx+28, ly+8), 0.60, theme, bold=True)
        lx += 150

# ---------- Distance Bands: Animated vertical bars (modern) ----------
def draw_distance_bars_moving(panel, x, y, w, h, segments, labels, colors, theme: Theme,
                              title="Distance bands (recent)", phase=0.0):
    draw_panel_card(panel, x, y, w, h, theme)
    ptext(panel, title, (x+12, y+32), 0.64, theme, bold=True)
    draw_divider_panel(panel, x+12, y+38, w-24, theme)
    chart_x, chart_y, chart_w, chart_h = x+52, y+52, w-64, h-110
    cv2.rectangle(panel, (chart_x, chart_y), (chart_x+chart_w, chart_y+chart_h), theme.panel_bg, -1)
    total = sum(max(0, s) for s in segments)
    ymax = max(1, max(segments) if segments else 1)
    draw_axes(panel, chart_x, chart_y, chart_w, chart_h, theme,
              xticks=max(3, len(segments)), yticks=4, ymin=0, ymax=float(ymax))
    if total <= 0:
        ptext(panel, "No distances", (x+14, y+chart_h), 0.56, theme, bold=True, secondary=True)
        return
    n = len(segments)
    gap = 10
    bar_w = max(12, (chart_w - gap*(n-1)) // max(1, n))
    for i, (s, col) in enumerate(zip(segments, colors)):
        s = max(0, int(s))
        bh = int((s / float(ymax)) * chart_h) if ymax > 0 else 0
        bx = chart_x + i*(bar_w + gap)
        by = chart_y + chart_h - bh
        cv2.rectangle(panel, (bx, by), (bx+bar_w, chart_y+chart_h), col, -1)
        stripe = panel.copy()
        spacing = 14
        speed   = 60 + 90 * (s / float(max(1, ymax)))
        shift = int((phase * speed) % spacing)
        for dx in range(-chart_h, bar_w+chart_h, spacing):
            p1 = (bx + dx + shift, by)
            p2 = (bx + dx + bh + shift, chart_y + chart_h)
            cv2.line(stripe, p1, p2, (255,255,255), 1, cv2.LINE_AA)
        cv2.addWeighted(stripe, 0.10, panel, 0.90, 0, panel)
        cv2.rectangle(panel, (bx, by), (bx+bar_w, chart_y+chart_h), theme.panel_border, 1)
        ptext(panel, str(s), (bx + bar_w//2 - 10, by - 8), 0.56, theme, bold=True)
    lx, ly = x+14, y+chart_h+72
    for lab, s, col in zip(labels, segments, colors):
        cv2.rectangle(panel, (lx, ly-12), (lx+22, ly+8), col, -1)
        ptext(panel, f"{lab}: {int(s)}", (lx+28, ly+8), 0.60, theme, bold=True)
        lx += 150

# ---------- Modern sparkline (no axes) ----------
def draw_sparkline_noaxes(panel, x, y, w, h, series, color, theme: Theme, title=None, phase=0.0):
    draw_panel_card(panel, x, y, w, h, theme)
    if title: ptext(panel, title, (x+12, y+32), 0.64, theme, bold=True)
    chart_x, chart_y, chart_w, chart_h = x+16, y+44, w-32, h-58
    cv2.rectangle(panel, (chart_x, chart_y), (chart_x+chart_w, chart_y+chart_h), theme.panel_bg, -1)
    s = list(series) if series else [0]
    ymax = max(1.0, max(s))
    data = resample_to_width(s, chart_w)
    prev = None
    for i, v in enumerate(data):
        yy = chart_y + chart_h - int((v / ymax) * chart_h)
        if prev is not None:
            cv2.line(panel, (chart_x+i-1, prev), (chart_x+i, yy), color, 2, cv2.LINE_AA)
        prev = yy
    overlay = panel.copy()
    sweep_x = chart_x + int((phase*120) % (chart_w+60)) - 30
    cv2.rectangle(overlay, (sweep_x, chart_y), (sweep_x+30, chart_y+chart_h), (255,255,255), -1)
    cv2.addWeighted(overlay, 0.05, panel, 0.95, 0, panel)

# ---------- Streaming stacked timeline (distance bands over time) ----------
def draw_distance_timeline(panel, x, y, w, h, history_tuples, colors, theme: Theme, title="Distance bands:timeline"):
    draw_panel_card(panel, x, y, w, h, theme)
    ptext(panel, title, (x+12, y+32), 0.64, theme, bold=True)
    draw_divider_panel(panel, x+12, y+38, w-24, theme)
    chart_x, chart_y, chart_w, chart_h = x+16, y+50, w-32, h-72
    cv2.rectangle(panel, (chart_x, chart_y), (chart_x+chart_w, chart_y+chart_h), theme.panel_bg, -1)

    if not history_tuples:
        ptext(panel, "No recent data", (x+18, y+h//2), 0.60, theme, bold=True, secondary=True)
        return

    hist = list(history_tuples)
    data = resample_to_width(hist, chart_w)
    for i, t in enumerate(data):
        vals = [max(0, int(v)) for v in t]
        tot = sum(vals)
        if tot <= 0: continue
        base_y = chart_y + chart_h
        for v, col in zip(vals, colors):
            seg_h = int(chart_h * (v / tot))
            if seg_h <= 0: continue
            cy1 = base_y - seg_h
            cv2.line(panel, (chart_x+i, cy1), (chart_x+i, base_y), col, 2, cv2.LINE_AA)
            base_y = cy1
    cv2.rectangle(panel, (chart_x, chart_y), (chart_x+chart_w, chart_y+chart_h), theme.panel_border, 1)

# ---------- Drowsiness (EAR/MAR) ----------
LEFT_EYE_UP = [159, 158]
LEFT_EYE_LO = [145, 153]
LE_L, LE_R  = 33, 133
RIGHT_EYE_UP = [386, 385]
RIGHT_EYE_LO = [374, 380]
RE_L, RE_R   = 263, 362
MOUTH_UP = 13; MOUTH_LO = 14; MOUTH_L = 78; MOUTH_R = 308

def dist_pt(p1, p2): return math.hypot(p1[0]-p2[0], p1[1]-p2[1])
def eye_aspect_ratio(lm, W, H, Uidx, Lidx, Lcorner, Rcorner):
    up = np.mean([(lm[i].x*W, lm[i].y*H) for i in Uidx], axis=0)
    lo = np.mean([(lm[i].x*W, lm[i].y*H) for i in Lidx], axis=0)
    lc = (lm[Lcorner].x*W, lm[Lcorner].y*H)
    rc = (lm[Rcorner].x*W, lm[Rcorner].y*H)
    V = dist_pt(up, lo); Hh = dist_pt(lc, rc) + 1e-6
    return float(V / Hh)
def mouth_aspect_ratio(lm, W, H):
    up = (lm[MOUTH_UP].x*W, lm[MOUTH_UP].y*H)
    lo = (lm[MOUTH_LO].x*W, lm[MOUTH_LO].y*H)
    lc = (lm[MOUTH_L].x*W, lm[MOUTH_L].y*H)
    rc = (lm[MOUTH_R].x*W, lm[MOUTH_R].y*H)
    V = dist_pt(up, lo); Hh = dist_pt(lc, rc) + 1e-6
    return float(V / Hh)

def draw_full_green_mesh_full(image_bgr, face_landmarks, W, H):
    spec_line = mp_drawing.DrawingSpec(color=(0, 200, 0), thickness=1)
    spec_point = mp_drawing.DrawingSpec(color=(0, 220, 0), thickness=1, circle_radius=0)
    try:
        mp_drawing.draw_landmarks(
            image=image_bgr,
            landmark_list=face_landmarks,
            connections=mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=spec_point,
            connection_drawing_spec=spec_line
        )
        mp_drawing.draw_landmarks(
            image=image_bgr,
            landmark_list=face_landmarks,
            connections=mp_face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=spec_line
        )
        mp_drawing.draw_landmarks(
            image=image_bgr,
            landmark_list=face_landmarks,
            connections=mp_face_mesh.FACEMESH_IRISES,
            landmark_drawing_spec=None,
            connection_drawing_spec=spec_line
        )
    except Exception:
        for lm in face_landmarks.landmark:
            x, y = int(lm.x * W), int(lm.y * H)
            if 0 <= x < W and 0 <= y < H:
                cv2.circle(image_bgr, (x, y), 1, (0, 200, 0), -1, cv2.LINE_AA)

# ---------- Sound ----------
class Sounder:
    def __init__(self, beep_path, alarm_path):
        self.beep_path = beep_path
        self.alarm_path = alarm_path
        self.alarm_on = False
        self.last_beep = 0.0
        self.beep_cooldown = 0.6
        self.pg_ok = PG_OK
        if self.pg_ok:
            try:
                self.sfx_beep  = pygame.mixer.Sound(self.beep_path) if os.path.exists(self.beep_path) else None
                self.sfx_alarm = pygame.mixer.Sound(self.alarm_path) if os.path.exists(self.alarm_path) else None
                if self.sfx_alarm: self.sfx_alarm.set_volume(0.85)
            except Exception as e:
                print("[WARN] pygame sound load failed:", e)
                self.pg_ok = False
    def _afplay(self, path, block=False):
        if not os.path.exists(path): return
        cmd = ["afplay", path]
        try:
            if block: subprocess.Popen(cmd).wait()
            else: subprocess.Popen(cmd)
        except Exception: pass
    def beep(self):
        now = time.time()
        if now - self.last_beep < self.beep_cooldown: return
        self.last_beep = now
        if self.pg_ok and getattr(self, "sfx_beep", None):
            try: self.sfx_beep.play()
            except Exception: self._afplay(self.beep_path, block=False)
        else: self._afplay(self.beep_path, block=False)
    def start_alarm(self):
        if self.alarm_on: return
        self.alarm_on = True
        if self.pg_ok and getattr(self, "sfx_alarm", None):
            try: self.sfx_alarm.play(loops=-1)
            except Exception: self._afplay(self.alarm_path, block=False)
        else: self._afplay(self.alarm_path, block=False)
    def stop_alarm(self):
        if not self.alarm_on: return
        self.alarm_on = False
        if self.pg_ok and getattr(self, "sfx_alarm", None):
            try: self.sfx_alarm.stop()
            except Exception: pass

# ---------- Telegram notify (optional) ----------
def send_telegram(token: str, chat_id: str, text: str):
    if not token or not chat_id: return
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        requests.post(url, data={"chat_id": chat_id, "text": text}, timeout=4)
    except Exception:
        pass

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="Road AI + Driver Drowsiness — Real-Time Scheduler & Animated Charts")
    ap.add_argument("--source-road", type=str, default=r"C:\Users\g.shajea0302\Documents\Tameez\video3.mov")
    ap.add_argument("--source-driver", type=str, default="0")
    ap.add_argument("--driver-flip", action="store_true")
    ap.add_argument("--weights", type=str, default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--hfov-deg", type=float, default=78.0)
    ap.add_argument("--vfov-deg", type=float, default=None)
    ap.add_argument("--height-person", type=float, default=1.70)
    ap.add_argument("--height-car", type=float, default=1.50)
    ap.add_argument("--height-bus", type=float, default=3.00)
    ap.add_argument("--height-truck", type=float, default=3.00)
    ap.add_argument("--sidebar", type=int, default=980)
    ap.add_argument("--cam-scale", type=float, default=0.70)
    ap.add_argument("--save", type=str, default="")
    ap.add_argument("--speed-limit", type=float, default=50.0)
    ap.add_argument("--count-line", action="store_true")
    ap.add_argument("--line-y", type=int, default=0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--beep", type=str, default="/Users/ahmadtubaishat/Desktop/beep.mp3")
    ap.add_argument("--alarm", type=str, default="/Users/ahmadtubaishat/Desktop/alarm.mp3")
    # optional telegram for drowsiness — DEFAULTED TO YOUR BOT + CHAT
    ap.add_argument("--tg-token", type=str, default="8242435163:AAHbXfz_zNSEIGz5Trsm_0QDk1X6t6B1cBw")
    ap.add_argument("--tg-chat",  type=str, default="1337613901")
    # eye-closure timing knobs
    ap.add_argument("--eyes-beep-after", type=float, default=0.0, help="Seconds of continuous eye closure before beep")
    ap.add_argument("--eyes-alarm-after", type=float, default=2.0, help="Seconds of continuous eye closure before alarm+telegram")
    ap.add_argument("--eyes-tg-cooldown", type=float, default=30.0, help="Min seconds between Telegram alerts")
    args = ap.parse_args()

    TARGET_LABELS={"person","car","bus","truck","traffic light"}
    VEH_LABELS={"car","bus","truck"}
    HEIGHTS={"person":args.height_person,"car":args.height_car,"bus":args.height_bus,"truck":args.height_truck}

    # open sources
    srcR = args.source_road
    road_src = srcR if not (isinstance(srcR, str) and srcR.isdigit()) else int(srcR)
    capR = cv2.VideoCapture(road_src)
    assert capR.isOpened(), f"Error opening road source: {srcR}"
    RW = int(capR.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    RH = int(capR.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    rfps = capR.get(cv2.CAP_PROP_FPS); rfps = rfps if rfps and rfps>0 else 30.0

    srcD = args.source_driver
    drv_src = srcD if not (isinstance(srcD, str) and srcD.isdigit()) else int(srcD)
    capD = cv2.VideoCapture(drv_src)
    D_OK = capD.isOpened()
    if not D_OK:
        print("[WARN] Cannot open driver source; showing placeholder.")
        DW, DH = RW, RH
    else:
        DW = int(capD.get(cv2.CAP_PROP_FRAME_WIDTH)) or RW
        DH = int(capD.get(cv2.CAP_PROP_FRAME_HEIGHT)) or RH

    # layout
    PAD=16; GAP=16
    cam_scale = max(0.40, min(1.00, float(args.cam_scale)))
    CamW = int(RW * cam_scale); CamH = int(RH * cam_scale)
    DrvW = CamW; DrvH = int(CamW * (DH / max(1.0, DW)))
    sxR, syR = CamW / float(RW), CamH / float(RH)

    SIDE_W = max(560, int(args.sidebar))
    base_h = PAD + CamH + GAP + DrvH + PAD
    CANVAS_W = PAD + CamW + GAP + SIDE_W + PAD
    CANVAS_H = int(base_h * 1.0)

    cam_x, cam_y = PAD, PAD
    driv_x, driv_y = PAD, PAD + CamH + GAP
    panel_x, panel_y = PAD + CamW + GAP, PAD

    writer=None
    if args.save:
        fourcc=cv2.VideoWriter_fourcc(*"mp4v")
        writer=cv2.VideoWriter(args.save, fourcc, rfps, (CANVAS_W, CANVAS_H))
        print(f"[INFO] Saving annotated video to: {args.save}")

    # model
    det_pt = ensure_weight(args.weights)
    print(f"[INFO] Loading detector: {det_pt}")
    model = YOLO(det_pt)
    if args.device:
        try: model.to(args.device)
        except Exception as e: print(f"[WARN] Could not move model to '{args.device}': {e}")
    names = model.names
    id_to_name = names if isinstance(names, dict) else {i:n for i,n in enumerate(names)}
    name_to_id = {v:k for k,v in id_to_name.items()}
    wanted = [n for n in ["person","car","bus","truck","traffic light"] if n in name_to_id]
    wanted_ids = [name_to_id[n] for n in wanted]

    # focal
    vFOV = args.vfov_deg if args.vfov_deg is not None else vfov_from_hfov(args.hfov_deg, RW, RH)
    f_pixels = f_pixels_from_vfov(vFOV, RH)
    f_saved  = load_calibration()
    if f_saved is not None: f_pixels = f_saved
    print(f"[INFO] f_pixels used: {f_pixels:.2f} (vFOV={vFOV:.2f}°, src={RW}x{RH})")

    # runtime state
    last_state = {}
    speed_ema = defaultdict(lambda: 0.0)
    speed_disp = defaultdict(lambda: 0.0)
    last_speed_update = defaultdict(lambda: 0.0)
    SPEED_UPDATE_EVERY = 4.0

    speed_history_person  = deque(maxlen=1500)
    speed_history_vehicle = deque(maxlen=1500)
    det_conf_hist = deque(maxlen=5000)
    class_counts_window = deque(maxlen=320)
    distbands_window = deque(maxlen=320)

    # NEW: history for bottom charts
    fps_hist    = deque(maxlen=800)
    objects_hist= deque(maxlen=800)
    vehicles_hist=deque(maxlen=800)

    # NEW: animated KPI display values (moving numbers)
    moving_kpi = {"objs":0.0, "veh":0.0, "avg":0.0, "per":0.0, "fps":0.0}

    active_tab = 0
    speed_limit = float(args.speed_limit)
    conf_thr = float(args.conf)
    use_count_line = bool(args.count_line)
    line_y_src = int(0.65*RH) if args.line_y == 0 else int(args.line_y)
    class_counts_cross = defaultdict(int)
    crossed_ids = set()

    sounds = Sounder(args.beep, args.alarm)
    last_tl_beep = 0.0

    # drowsiness vars
    EAR_hist = deque(maxlen=420)
    EAR_trend = deque(maxlen=2400)
    MAR_hist = deque(maxlen=420)
    PERCLOS_WIN = 180

    blink_times = deque(maxlen=1500)
    yawn_times  = deque(maxlen=1500)

    CALIB_SECONDS = 3.0
    ear_samples = []
    calib_done = False
    ear_open_baseline = 0.28
    ear_closed_thr = 0.22
    t_calib_start = time.time()
    last_sleep_notify = 0.0

    # blink state
    eye_closed_prev = False
    eye_closed_start = 0.0
    blink_flash_until = 0.0
    BLINK_MAX_SEC = 0.35

    # eye-closure timers for beep/alarm/telegram
    eyes_closed_since = None
    eyes_beep_done = False
    eyes_alarm_done = False

    if MP_OK and D_OK:
        face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    else:
        face_mesh = None

    win = "Adaptive Real-Time AI Road-Safety Ecosystem"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, CANVAS_W, CANVAS_H)

    # Real-time scheduler
    stream_start = time.time()
    frames_out = 0
    frame_period = 1.0 / float(rfps)
    is_file_src = isinstance(road_src, str)

    t_prev = time.time()
    paused = False

    dist_style = "bars"   # "bars" | "stacked"

    while True:
        loop_start = time.time()

        if not paused:
            okR, frameR = capR.read()
            if not okR:
                if args.loop and isinstance(road_src, str):
                    capR.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    stream_start = time.time()
                    frames_out = 0
                    continue
                break
            okD, frameD = (capD.read() if D_OK else (False, None))
            if okD and args.driver_flip and frameD is not None:
                frameD = cv2.flip(frameD, 1)

        theme = Theme()
        canvas = np.full((CANVAS_H, CANVAS_W, 3), theme.bg, dtype=np.uint8)

        # ------ Road block ------
        draw_camera_frame(canvas, cam_x, cam_y, CamW, CamH, theme)
        frameR_disp = cv2.resize(frameR, (CamW, CamH), interpolation=cv2.INTER_AREA)
        canvas[cam_y:cam_y+CamH, cam_x:cam_x+CamW] = frameR_disp

        yout = model.track(frameR, conf=conf_thr, persist=True, classes=wanted_ids, verbose=False)
        det = yout[0] if yout else None

        boxes_src, labels_list, confs_list, tids_list = [], [], [], []
        if det and det.boxes is not None and len(det.boxes) > 0:
            bxyxy = det.boxes.xyxy.cpu().numpy()
            cidx  = det.boxes.cls.int().cpu().tolist()
            confs = det.boxes.conf.cpu().numpy().tolist()
            tids  = det.boxes.id
            tids  = (tids.int().cpu().tolist() if tids is not None else list(range(len(bxyxy))))
            for (x1,y1,x2,y2), ci, cf, tid in zip(bxyxy, cidx, confs, tids):
                lbl = id_to_name.get(ci, str(ci))
                if lbl not in TARGET_LABELS: continue
                boxes_src.append(list(map(int, [x1,y1,x2,y2])))
                labels_list.append(lbl)
                confs_list.append(float(cf))
                tids_list.append(int(tid))

        for c in confs_list: det_conf_hist.append(float(c))

        vehicles=[]; tl_list=[]
        if use_count_line:
            ly_disp = cam_y + int(line_y_src * syR)
            cv2.line(canvas, (cam_x, ly_disp), (cam_x+CamW, ly_disp), (0,0,255), 2)
            put_text(canvas, "Count Line", (cam_x+12, ly_disp-8), 0.56, (255,255,255), 1)

        b0=b1=b2=b3=0

        now_time = time.time()
        for (x1,y1,x2,y2), lbl, cf, tid in zip(boxes_src, labels_list, confs_list, tids_list):
            x1o, y1o = int(x1*sxR)+cam_x, int(y1*syR)+cam_y
            x2o, y2o = int(x2*sxR)+cam_x, int(y2*syR)+cam_y
            h_src = max(1, y2-y1)

            if lbl == "traffic light":
                roi = frameR[max(0,y1):min(RH,y2), max(0,x1):min(RW,x2)]
                tl_label, tl_conf = classify_hsv(roi)
                color = TL_COL.get(tl_label, (170,170,170))
                cv2.rectangle(canvas,(x1o,y1o),(x2o,y2o),color,2)
                draw_label_box(canvas, x1o, y1o, [f"traffic light  {tl_label}", f"conf {tl_conf:.2f}"], theme)
                cx,cy = int((x1+x2)/2*sxR)+cam_x, int((y1+y2)/2*syR)+cam_y
                tl_list.append({"center":(cx,cy), "label":tl_label, "conf":tl_conf, "color":color})
                if tl_label in ("red","yellow") and (time.time() - last_tl_beep) > 2.0:
                    sounds.beep(); last_tl_beep = time.time()
                continue

            color = CL_COL.get(lbl, (160,160,160))
            dist_m=None
            if lbl in ("person","car","bus","truck"):
                Hpri = HEIGHTS[lbl]
                dist_m = compute_distance_m(Hpri, f_pixels, h_src)
                if dist_m is not None:
                    if dist_m < 5: b0 += 1
                    elif dist_m < 10: b1 += 1
                    elif dist_m < 20: b2 += 1
                    else: b3 += 1

            speed_kmh=None
            last=last_state.get(tid)
            if last and dist_m is not None and last.get("dist") is not None:
                dt=max(1e-3, now_time-last["time"])
                v_mps=(dist_m-last["dist"])/dt
                spd=abs(v_mps)*3.6
                if lbl in VEH_LABELS: spd *= VEH_SPEED_MULT
                speed_ema[tid] = 0.7*speed_ema[tid] + 0.3*spd
                if now_time - last_speed_update[tid] >= SPEED_UPDATE_EVERY:
                    speed_disp[tid] = speed_ema[tid]
                    last_speed_update[tid] = now_time
                speed_kmh = speed_disp[tid]
                if lbl == "person": speed_history_person.append(speed_kmh)
                elif lbl in VEH_LABELS: speed_history_vehicle.append(speed_kmh)

            last_state[tid]={"time":now_time,"dist":dist_m,"foot":(int(((x1+x2)/2)*sxR)+cam_x, int(y2*syR)+cam_y),"label":lbl}

            cv2.rectangle(canvas,(x1o,y1o),(x2o,y2o),color,2)
            top = f"ID:{tid}  {lbl}  {cf:.2f}"
            bot = f"{(dist_m or 0):.1f} m   {(speed_kmh or 0):.1f} km/h"
            draw_label_box(canvas, x1o, y1o, [top, bot], theme)

            if use_count_line and lbl in {"person","car","bus","truck"}:
                cx_src = (x1 + x2) // 2
                cy_src = (y1 + y2) // 2
                cx_disp = int(cx_src*sxR)+cam_x; cy_disp = int(cy_src*syR)+cam_y
                cv2.circle(canvas, (cx_disp, cy_disp), 3, (0,0,255), -1)
                if cy_src > line_y_src and tid not in crossed_ids:
                    crossed_ids.add(tid); class_counts_cross[lbl] += 1

            if lbl in VEH_LABELS:
                vehicles.append({"tid":tid, "dist":dist_m or 0.0, "speed":speed_kmh or 0.0})

        distbands_window.append((b0,b1,b2,b3))
        class_counts_window.append(Counter([l for l in labels_list if l in ("person","car","bus","truck")]))

        # vectors to traffic light
        cx_img, cy_img = cam_x + CamW//2, cam_y + CamH//2
        for tl in tl_list:
            tx,ty = tl["center"]
            cv2.arrowedLine(canvas, (cx_img,cy_img), (tx,ty), tl["color"], 2, tipLength=0.15)
        if tl_list:
            for v in vehicles:
                ls = last_state.get(v["tid"], {})
                vx,vy = ls.get("foot",(None,None))
                if vx is None: continue
                best_d=1e9; best_center=None
                for tl in tl_list:
                    tx,ty=tl["center"]; d=math.hypot(tx-vx, ty-vy)
                    if d<best_d: best_d=d; best_center=(tx,ty)
                if best_center is not None:
                    cv2.arrowedLine(canvas, (vx,vy), best_center, (240,240,240), 2, tipLength=0.15)

        # ------ Driver block ------
        draw_camera_frame(canvas, driv_x, driv_y, DrvW, DrvH, theme)
        if D_OK and frameD is not None:
            frameD_disp = cv2.resize(frameD, (DrvW, DrvH), interpolation=cv2.INTER_AREA)
            d_disp = frameD_disp.copy()
        else:
            d_disp = np.full((DrvH, DrvW, 3), (30,30,30), np.uint8)
            put_text(d_disp, "Driver camera not available", (12, 28), 0.6, (200,200,200), 2)

        d_status = "NO FACE"
        ear_val = mar_val = perclos = 0.0

        if MP_OK and D_OK and frameD is not None:
            if 'face_mesh' in locals() and face_mesh is not None:
                rgb = cv2.cvtColor(frameD, cv2.COLOR_BGR2RGB)
                res = face_mesh.process(rgb)
            else:
                res = None

            if res and res.multi_face_landmarks:
                fl = res.multi_face_landmarks[0]
                draw_full_green_mesh_full(d_disp, fl, DrvW, DrvH)

                lm = fl.landmark
                le = eye_aspect_ratio(lm, DrvW, DrvH, LEFT_EYE_UP, LEFT_EYE_LO, LE_L, LE_R)
                re = eye_aspect_ratio(lm, DrvW, DrvH, RIGHT_EYE_UP, RIGHT_EYE_LO, RE_L, RE_R)
                ear_val = max(0.0, min(1.0, (le + re) / 2.0))
                mar_val = mouth_aspect_ratio(lm, DrvW, DrvH)

                nowd = time.time()
                if not calib_done:
                    if nowd - t_calib_start < 3.0:
                        if ear_val > 0.18: ear_samples.append(ear_val)
                    else:
                        if len(ear_samples) >= 8:
                            ear_open_baseline = float(np.median(ear_samples))
                        ear_closed_thr = float(max(0.16, min(0.30, ear_open_baseline * 0.62)))
                        calib_done = True
                        print(f"[CALIB] EAR baseline={ear_open_baseline:.3f}  closed_thr={ear_closed_thr:.3f}")

                EAR_hist.append(ear_val); EAR_trend.append(ear_val); MAR_hist.append(mar_val)
                thr = ear_closed_thr if calib_done else 0.22

                # Continuous-closure timer for beep → alarm → telegram
                eye_closed_now = (ear_val < thr)
                if eye_closed_now:
                    if eyes_closed_since is None:
                        eyes_closed_since = nowd
                        eyes_beep_done = False
                        eyes_alarm_done = False
                    elapsed = nowd - eyes_closed_since
                    if (not eyes_beep_done) and elapsed >= float(args.eyes_beep_after):
                        sounds.beep()
                        eyes_beep_done = True
                    if (not eyes_alarm_done) and elapsed >= float(args.eyes_alarm_after):
                        # alarm starts here; send Telegram once at start (rate-limited)
                        if not sounds.alarm_on:
                            sounds.start_alarm()
                        if (nowd - last_sleep_notify) > float(args.eyes_tg_cooldown):
                            send_telegram(args.tg_token, args.tg_chat, "⚠️ DRIVER SLEEP DETECTED!")
                            last_sleep_notify = nowd
                        eyes_alarm_done = True
                else:
                    eyes_closed_since = None
                    eyes_beep_done = False
                    eyes_alarm_done = False
                    sounds.stop_alarm()

                # Label state (no extra alarm/send here — handled above)
                state_sleeping = eye_closed_now
                if state_sleeping:
                    d_status = "SLEEP" if (len(EAR_hist) > 30 and all(e < thr for e in list(EAR_hist)[-30:])) else "BLINK"
                else:
                    d_status = "AWAKE"

                closed = sum(1 for e in list(EAR_hist)[-PERCLOS_WIN:] if e < thr)
                perclos = (closed / float(min(PERCLOS_WIN, len(EAR_hist)))) if len(EAR_hist) else 0.0

                # Blink detect (visual only)
                if eye_closed_now and not eye_closed_prev:
                    eye_closed_start = nowd
                if not eye_closed_now and eye_closed_prev:
                    dur = nowd - eye_closed_start
                    if 0.05 <= dur <= BLINK_MAX_SEC:
                        blink_times.append(nowd)
                        blink_flash_until = nowd + 0.6
                eye_closed_prev = eye_closed_now
                if not state_sleeping and nowd < blink_flash_until:
                    d_status = "BLINK"

                bx, by = 12, 12
                col = (0,0,255) if d_status == "SLEEP" else (255,255,255)
                put_text(d_disp, f"Driver: {d_status}", (bx, by+18), 0.72, col, 2)
                put_text(d_disp, f"EAR {ear_val:.2f} (thr {thr:.2f})  MAR {mar_val:.2f}", (bx, by+44), 0.62, (255,255,255), 2)
                put_text(d_disp, f"PERCLOS {perclos:.2f}  CALIB {'OK' if calib_done else '…'}", (bx, by+66), 0.62, (200,255,200), 2)
            else:
                sounds.stop_alarm()
                d_status = "NO FACE"

        now_trim = time.time()
        while blink_times and now_trim - blink_times[0] > 60.0: blink_times.popleft()
        while yawn_times  and now_trim - yawn_times[0]  > 60.0: yawn_times.popleft()

        canvas[driv_y:driv_y+DrvH, driv_x:driv_x+DrvW] = d_disp

        # ------ Right panel ------
        panel = canvas[:, panel_x:panel_x+SIDE_W]
        draw_panel_fill(panel, theme)
        X=0; Y=0; Wp=SIDE_W

        draw_panel_card(panel, X, Y, Wp, 76, theme)
        ptext(panel, "Road AI", (12, Y+48), 1.00, theme, bold=True)
        draw_panel_chip(panel, Wp-110, Y+18, "LIVE", theme)
        Y += 76 + 12

        seg_h = 50
        active_tab = 0 if 'active_tab' not in locals() else active_tab
        draw_panel_segments(panel, X, Y, Wp, seg_h, ["Overview","Advisor","Vehicles"], active_tab, theme)
        Y += seg_h + 16

        # metrics
        total_objects = len(labels_list)
        total_vehicles = sum(1 for l in labels_list if l in VEH_LABELS)
        combined = list(speed_history_person) + list(speed_history_vehicle)
        avg_speed = (sum(combined)/len(combined)) if combined else 0.0

        fps_show = 1.0 / max(1e-3, (time.time() - t_prev))
        fps_hist.append(fps_show)
        objects_hist.append(total_objects)
        vehicles_hist.append(total_vehicles)

        moving_kpi["objs"] += (total_objects - moving_kpi["objs"]) * 0.18
        moving_kpi["veh"]  += (total_vehicles - moving_kpi["veh"]) * 0.18
        moving_kpi["avg"]  += (avg_speed - moving_kpi["avg"]) * 0.15
        perclos_show_raw = (sum(1 for e in list(EAR_hist)[-180:] if calib_done and e < ear_closed_thr)/180.0) if calib_done else 0.0
        moving_kpi["per"] += (perclos_show_raw - moving_kpi["per"]) * 0.12
        moving_kpi["fps"] += (fps_show - moving_kpi["fps"]) * 0.25

        if active_tab == 0:
            # KPIs
            kpi_h = 100
            col_w = (Wp - 32) // 3
            draw_panel_kpi(panel, X, Y, col_w, kpi_h, "OBJECTS", f"{int(moving_kpi['objs']):d}", theme.panel_accent, theme)
            draw_panel_kpi(panel, X+col_w+16, Y, col_w, kpi_h, "VEHICLES", f"{int(moving_kpi['veh']):d}", (110,200,110), theme)
            draw_panel_kpi(panel, X+2*(col_w+16), Y, col_w, kpi_h, "AVG SPEED", f"{moving_kpi['avg']:.1f} km/h", (160,190,255), theme)
            Y += kpi_h + 18

            # Sleep Status
            box_h = 138
            draw_panel_card(panel, 12, Y, Wp-24, box_h, theme)
            cx, cy = 24+52, Y + box_h//2
            r = 44
            cv2.circle(panel, (cx, cy), r, (210,210,210), -1, cv2.LINE_AA)
            cv2.circle(panel, (cx, cy), r, theme.panel_border, 2, cv2.LINE_AA)
            ey = cy - 14
            if d_status == "SLEEP":
                cv2.line(panel, (cx-20, ey), (cx-4, ey), (40,40,40), 3)
                cv2.line(panel, (cx+4, ey), (cx+20, ey), (40,40,40), 3)
                cv2.putText(panel, "Z", (cx + r - 18, cy - r + 24), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
            elif d_status == "BLINK":
                cv2.line(panel, (cx-20, ey), (cx-4, ey), (40,40,40), 3)
                cv2.circle(panel, (cx+12, ey), 4, (40,40,40), -1, cv2.LINE_AA)
            else:
                cv2.circle(panel, (cx-12, ey), 4, (40,40,40), -1, cv2.LINE_AA)
                cv2.circle(panel, (cx+12, ey), 4, (40,40,40), -1, cv2.LINE_AA)
            status_text = "SLEEP" if d_status=="SLEEP" else ("BLINK " if d_status=="BLINK" else ("AWAKE " if d_status=="AWAKE" else "NO FACE"))
            color = (0,0,255) if d_status=="SLEEP" else ((0,200,200) if d_status=="BLINK" else (110,200,110))
            ptext(panel, "Driver status", (24+120, Y+42), 0.70, theme, bold=True, secondary=True)
            cv2.putText(panel, status_text, (24+120, Y+92), cv2.FONT_HERSHEY_DUPLEX, 0.98*UI_SCALE, color, 2, cv2.LINE_AA)
            Y += box_h + 18

            # Traffic light widget (compact)
            tl_state, tl_conf = ("unknown", 0.0)
            if tl_list:
                tl_sorted = sorted(
                    tl_list,
                    key=lambda d: (math.hypot(d["center"][0] - (cam_x + CamW // 2),
                                              d["center"][1] - (cam_y + CamH // 2)),
                                   -d["conf"])
                )
                tl_state, tl_conf = tl_sorted[0]["label"], tl_sorted[0]["conf"]

            box_h = 260
            draw_panel_card(panel, 12, Y, Wp-24, box_h, theme)
            pad = 16
            housing_w = 200
            hx, hy = 12+pad, Y+16
            hh = box_h-32
            cv2.rectangle(panel, (hx, hy), (hx+housing_w, hy+hh), (66,66,90), -1, cv2.LINE_AA)
            cv2.rectangle(panel, (hx, hy), (hx+housing_w, hy+hh), (40,40,60), 2, cv2.LINE_AA)
            r = 28
            inner_h = hh - 38
            spacing = (inner_h - 3*(2*r)) // 2
            cx0 = hx + housing_w//2
            y1 = hy + 16 + r
            y2 = y1 + 2*r + spacing
            y3 = y2 + 2*r + spacing
            def bulb(center, r, color, on, conf=1.0):
                cx1, cy1 = center
                cv2.circle(panel, (cx1, cy1), r+6, (40, 40, 55), -1, cv2.LINE_AA)
                cv2.circle(panel, (cx1, cy1), r+4, (85, 85, 110), 2, cv2.LINE_AA)
                base = color if on else (95,95,95)
                cv2.circle(panel, (cx1, cy1), r, base, -1, cv2.LINE_AA)
                if on:
                    overlay = panel.copy()
                    cv2.circle(overlay, (cx1, cy1), int(r*1.5), color, -1, cv2.LINE_AA)
                    alpha = min(0.25 + 0.45 * float(conf), 0.75)
                    cv2.addWeighted(overlay, alpha, panel, 1-alpha, 0, panel)
            colors = {"red":(0,0,210), "yellow":(0,200,200), "green":(0,180,0)}
            active = tl_state if tl_state in colors else None
            bulb((cx0,y1), r, colors["red"],    active=="red",    tl_conf if active=="red" else 0.0)
            bulb((cx0,y2), r, colors["yellow"], active=="yellow", tl_conf if active=="yellow" else 0.0)
            bulb((cx0,y3), r, colors["green"],  active=="green",  tl_conf if active=="green" else 0.0)
            ptext(panel, "TRAFFIC LIGHT", (hx+housing_w+24, Y+42), 0.70, theme, bold=True)
            ptext(panel, f"state: {tl_state} ({tl_conf:.2f})", (hx+housing_w+24, Y+42+34), 0.60, theme, bold=True, secondary=True)
            Y += box_h + 18

            # Driver monitor KPIs
            kpi_h = 104
            col_w = (Wp - 32) // 3
            draw_panel_kpi(panel, X, Y, col_w, kpi_h, "DRIVER", d_status, (0,0,255) if d_status=="SLEEP" else (0,200,200) if d_status=="BLINK" else (110,200,110), theme)
            draw_panel_kpi(panel, X+col_w+16, Y, col_w, kpi_h, "PERCLOS", f"{moving_kpi['per']:.2f}", (0,200,200), theme)
            draw_panel_kpi(panel, X+2*(col_w+16), Y, col_w, kpi_h, "FPS", f"{moving_kpi['fps']:.1f}", (160,190,255), theme)
            Y += kpi_h + 18

            # Driver analytics charts
            block_h = 240
            left_w  = 260
            mid_w   = (Wp-24-left_w-16) // 2
            right_w = (Wp-24-left_w-16) - mid_w

            draw_panel_card(panel, 12, Y, left_w, block_h, theme)
            ptext(panel, "PERCLOS", (24, Y+36), 0.70, theme, bold=True)
            center = (12 + left_w//2, Y + block_h//2 + 8)
            draw_conf_ring(panel, center, 78, moving_kpi['per'], (0,200,200), theme)
            ptext(panel, f"{moving_kpi['per']*100:.0f}%", (center[0]-34, center[1]+10), 1.06, theme, bold=True)

            draw_line_chart(panel, 12+left_w+16, Y, mid_w, block_h, list(EAR_trend), (110,200,110), theme, title="EAR trend")
            draw_hist(panel, 12+left_w+16+mid_w+16, Y, right_w, block_h, list(EAR_hist), bins=14, color=(0,200,0), theme=theme, title="EAR histogram")
            Y += block_h + 18

            draw_line_chart(panel, X, Y, Wp, 180, list(speed_history_vehicle), (160,190,255), theme, title="Speed trend : vehicles (km/h)")
            Y += 180 + 18

            # Bottom row: Class mix + Distance bands (animated)
            col_gap = 16
            left_w2  = (Wp - 24 - col_gap)//2
            right_w2 = (Wp - 24 - col_gap) - left_w2
            left_x  = 12
            right_x = 12 + left_w2 + col_gap
            box_h2 = 270

            draw_panel_card(panel, left_x, Y, left_w2, box_h2, theme)
            ptext(panel, "Class Mix (recent)", (left_x+12, Y+34), 0.68, theme, bold=True)
            draw_divider_panel(panel, left_x+12, Y+40, left_w2-24, theme)
            agg = Counter()
            for c in class_counts_window: agg.update(c)
            classes = ["person","car","bus","truck"]
            values = [agg.get(k,0) for k in classes]
            colors_c = [CL_COL[k] for k in classes]
            total = sum(values)
            cx_d = left_x + 24 + 95
            cy_d = Y + 28 + 120
            if total > 0:
                start = -90
                r = 96; thickness = 30
                for v,col in zip(values, colors_c):
                    ang = int(360 * (v/total))
                    if ang>0: cv2.ellipse(panel, (cx_d, cy_d), (r, r), 0, start, start+ang, col, thickness, cv2.LINE_AA); start += ang
                cv2.circle(panel, (cx_d, cy_d), r, theme.panel_border, 1)
                cv2.circle(panel, (cx_d, cy_d), int(r*0.58), theme.panel_border, 1)
            else:
                ptext(panel, "No data", (left_x+12, Y+box_h2//2), 0.62, theme, bold=True, secondary=True)
            lx = left_x + 24 + 210
            ly = Y + 76
            for k,v in zip(classes, values):
                cv2.rectangle(panel, (lx, ly-12), (lx+22, ly+8), CL_COL[k], -1)
                ptext(panel, f"{k}: {v}", (lx+28, ly+8), 0.62, theme, bold=True); ly += 36

            bands_sum = np.array([0,0,0,0], dtype=np.int32)
            if len(distbands_window): bands_sum = np.sum(np.array(distbands_window), axis=0)
            labels_b = ["<5m", "5:10m", "10:20m", ">20m"]
            colors_b = [(0,0,255), (0,128,255), (0,200,200), (0,180,0)]
            phase = time.time()

            if dist_style == "bars":
                draw_distance_bars_moving(panel, right_x, Y, right_w2, box_h2,
                                          list(map(int, bands_sum)), labels_b, colors_b, theme,
                                          title="Distance bands (recent)", phase=phase)
            else:
                draw_stacked_bar_moving(panel, right_x, Y, right_w2, box_h2,
                                        list(map(int, bands_sum)), labels_b, colors_b, theme,
                                        title="Distance bands (recent)", phase=phase)
            Y += box_h2 + 18

            # FINAL: Live Metrics+ (fills remaining)
            foot_h = 52
            remaining = (CANVAS_H - panel_y - foot_h) - (Y + 8)
            if remaining > 90:
                top_h = remaining
                draw_panel_card(panel, 12, Y, Wp-24, top_h, theme)
                ptext(panel, "Live Metrics +", (24, Y+36), 0.70, theme, bold=True)
                row_y = Y + min(110, top_h//2)
                col_w = (Wp - 24 - 48) // 4
                labels_row = ["Objects", "Vehicles", "Avg km/h", "FPS"]
                vals_row   = [moving_kpi["objs"], moving_kpi["veh"], moving_kpi["avg"], moving_kpi["fps"]]
                fmt_row    = ["{:,.0f}", "{:,.0f}", "{:,.1f}", "{:,.1f}"]
                for i in range(4):
                    x0 = 24 + i*col_w
                    ptext(panel, labels_row[i], (x0, row_y-22), 0.56, theme, bold=False, secondary=True)
                    pulse = 0.4 + 0.6*abs(math.sin(time.time()*2.0 + i))
                    col = (int(110+pulse*90), int(200), int(200+pulse*30)) if i<2 else (160,190,255)
                    txt = fmt_row[i].format(vals_row[i])
                    cv2.putText(panel, txt, (x0, row_y), cv2.FONT_HERSHEY_DUPLEX, 0.98*UI_SCALE, col, 2, cv2.LINE_AA)
                spark_h = 64
                spark_y = Y + top_h - spark_h - 10
                if spark_y > Y + 48:
                    draw_sparkline_noaxes(panel, 24, spark_y, Wp-48, spark_h, list(objects_hist), (0,200,200), theme, title=None, phase=time.time())
                Y += top_h

        elif active_tab == 1:
            box_h = 300
            draw_panel_card(panel, X, Y, Wp, box_h, theme)
            ptext(panel, "Driving Advisor", (12, Y+40), 0.78, theme, bold=True)
            draw_divider_panel(panel, 12, Y+46, Wp-24, theme)
            alerts=[]
            red_ahead = any(t["label"]=="red" and t["conf"]>=0.65 for t in tl_list)
            max_vehicle_speed = max([v["speed"] for v in vehicles], default=0.0)
            if red_ahead and max_vehicle_speed > 5.0:
                alerts.append(("RED LIGHT AHEAD — slow down", (180,180,255)))
            for tid,data in last_state.items():
                if data.get("label")=="person" and data.get("dist") is not None and data["dist"] < 5.0:
                    alerts.append(("Pedestrian close (<5 m)", (0,220,255))); break
            if max_vehicle_speed > speed_limit:
                alerts.append((f"Overspeed > {speed_limit:.0f} km/h", (0,180,255)))
            if any(v["dist"] < 6.0 for v in vehicles):
                alerts.append(("Close vehicle (<6 m)", (0,180,255)))
            yline = Y + 84
            if not alerts:
                cv2.rectangle(panel, (12, yline-12), (Wp-12, yline+30), theme.panel_bg, -1)
                cv2.rectangle(panel, (12, yline-12), (Wp-12, yline+30), theme.panel_border, 1)
                ptext(panel, "ALL CLEAR – maintain safe distance.", (20, yline+14), 0.66, theme, bold=True, secondary=True)
            else:
                for msg,color in alerts[:8]:
                    cv2.rectangle(panel, (12, yline-12), (Wp-12, yline+30), theme.panel_bg, -1)
                    cv2.rectangle(panel, (12, yline-12), (Wp-12, yline+30), theme.panel_border, 1)
                    cv2.putText(panel, msg, (20, yline+14), cv2.FONT_HERSHEY_DUPLEX, 0.70*UI_SCALE, color, 2, cv2.LINE_AA)
                    yline += 46
            Y += box_h + 18

        else:
            table_h = 340
            draw_panel_card(panel, X, Y, Wp, table_h, theme)
            ptext(panel, "Vehicles (closest first)", (12, Y+40), 0.78, theme, bold=True)
            draw_divider_panel(panel, 12, Y+46, Wp-24, theme)
            cols = ["ID", "Distance", "Speed", ""]
            widths = [90, 200, 180, Wp-24-90-200-180]
            draw_panel_table_header(panel, 12, Y+68, cols, widths, theme)
            v_sorted = sorted(vehicles, key=lambda d: d["dist"])
            yrow = Y+98
            for idx, v in enumerate(v_sorted[:12]):
                zebra = (idx % 2 == 0)
                draw_panel_table_row(panel, 12, yrow, [f"#{v['tid']}", f"{v['dist']:.1f} m", f"{v['speed']:.1f} km/h"], widths, theme, zebra=zebra)
                pct = (v["speed"] / max(1.0, speed_limit))
                bar_fg = (0,0,255) if pct>1.0 else (160,190,255)
                draw_panel_progress(panel, 12+sum(widths[:-1])+12, yrow-18, widths[-1]-24, 14, pct, bar_fg, theme)
                yrow += 36
            Y += table_h

        # footer
        t_now = time.time()
        fps_show = 1.0 / max(1e-3, (t_now - t_prev))
        t_prev = t_now
        foot_h = 52
        draw_panel_card(panel, 0, CANVAS_H - panel_y - foot_h, Wp, foot_h, theme)
        ptext(panel,
              f"FPS {fps_show:.1f}   f_px {int(f_pixels)}   C refine   1/2/3 tabs   L count   T bands   "
              f"Space pause   R restart   F flip   A alarm   B beep   Q quit",
              (12, CANVAS_H - panel_y - 14), 0.60, theme, bold=True, secondary=True)

        # show/save
        cv2.imshow(win, canvas)
        if writer and not paused: writer.write(canvas)

        # scheduler
        frames_out += 1
        target_time = stream_start + frames_out * frame_period
        now_rt = time.time()
        if now_rt < target_time:
            time.sleep(target_time - now_rt)
        else:
            if is_file_src:
                lateness = now_rt - target_time
                nskip = min(20, int(lateness / frame_period))
                for _ in range(nskip):
                    capR.grab()
                    frames_out += 1

        # keys
        key=cv2.waitKey(1)&0xFF
        if key in (ord('q'), 27): break
        elif key == ord('1'): active_tab = 0
        elif key == ord('2'): active_tab = 1
        elif key == ord('3'): active_tab = 2
        elif key == ord(' '): paused = not paused
        elif key == ord('r'):
            if isinstance(road_src, str):
                capR.set(cv2.CAP_PROP_POS_FRAMES, 0); paused = False
                stream_start = time.time()
                frames_out = 0
        elif key == ord('f'):
            args.driver_flip = not args.driver_flip
            print(f"[INFO] driver_flip = {args.driver_flip}")
        elif key == ord('a'): sounds.start_alarm()
        elif key == ord('b'): sounds.beep()
        elif key == ord('['): speed_limit = max(10.0, speed_limit - 5.0)
        elif key == ord(']'): speed_limit = min(150.0, speed_limit + 5.0)
        elif key == ord('-'): conf_thr = max(0.05, conf_thr - 0.05)
        elif key == ord('='): conf_thr = min(0.95, conf_thr + 0.05)
        elif key == ord('l'): use_count_line = not use_count_line
        elif key == ord('t'):  # toggle bands style
            dist_style = "stacked" if dist_style == "bars" else "bars"
        elif key == ord('c'):
            if det is None or det.boxes is None or len(det.boxes)==0:
                print("[WARN] No detections to calibrate with. Try again."); continue
            det_heights=[]
            for (x1,y1,x2,y2), lbl in zip(boxes_src, labels_list):
                if lbl in ("person","car","bus","truck"):
                    det_heights.append((y2-y1, lbl))
            if det_heights:
                best_h, best_lbl = max(det_heights, key=lambda t:t[0])
                try:
                    D_known=float(input(f"[INPUT] Known distance to {best_lbl} (m): ").strip())
                    if D_known<=0: raise ValueError
                except Exception:
                    print("[ERROR] Invalid distance."); continue
                Hpri = HEIGHTS[best_lbl]
                f_pixels=(best_h * D_known) / Hpri
                save_calibration(f_pixels)
                print(f"[INFO] Refined focal via {best_lbl}: f_pixels={f_pixels:.2f}")
            else:
                print("[WARN] No suitable target visible for focal refinement.")

    if writer: writer.release()
    capR.release()
    if D_OK: capD.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()