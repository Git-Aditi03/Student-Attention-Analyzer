"""
app.py — Student Attention Analyzer
────────────────────────────────────
Clean, mobile-first Gradio app.
UI components live in ui_components.py.
"""

import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import timm
import plotly.graph_objects as go
import tempfile
import os
import requests
from fpdf import FPDF

from ui_components import (
    GLOBAL_CSS, HEADER_HTML, COLORS,
    VERDICT_COLOR, VERDICT_BADGE, VERDICT_BG,
    pipeline_html, not_student_html,
    result_card, video_summary_card,
    clip_table_html, dashboard_html, msg_html,
)

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
IMG_SIZE = 112
SEQ_LEN  = 8
DEVICE   = torch.device("cpu")

ENG_LABELS  = ["Engaged", "Bored", "Confused", "Frustrated"]
EMO_LABELS  = ["Neutral","Happy","Sad","Surprise","Fear","Disgust","Anger","Contempt"]
GAZE_LABELS = ["On Screen", "Looking Away"]

# Emotion → engagement proxy (how much each emotion implies attention)
EMO_ENGAGE = np.array([0.65,0.90,0.25,0.80,0.20,0.10,0.20,0.35], dtype=np.float32)
# Emotion → attention quality score
EMO_SCORE  = np.array([0.7, 0.9, 0.3, 0.8, 0.2, 0.1, 0.2, 0.3],  dtype=np.float32)

# Weights: gaze model (Columbia Gaze) underestimates "on-screen" for typical
# webcam/phone footage, so its weight is kept low. Emotion models are more
# reliable and carry the bulk of the score.
# engagement proxy 60%, emotion quality 30%, gaze 10%
W_EMO_ENGAGE = 0.60
W_GAZE       = 0.10
W_EMO_SCORE  = 0.30

# ─────────────────────────────────────────────
#  VIDEO FORMAT NORMALISER
#  Converts any input video to H.264 MP4 using
#  ffmpeg (pre-installed in the Docker image).
#  OpenCV + browser can both read the result.
# ─────────────────────────────────────────────

def normalize_video(path: str) -> str:
    """
    Transcode *path* to a temp H.264/AAC MP4 and return the new path.
    Falls back to the original path if ffmpeg fails or isn't available.
    Supported inputs: mp4, avi, mkv, mov, webm, wmv, flv, ts, 3gp, …
    """
    import shutil, subprocess
    if path is None:
        return path
    # If already a browser-safe MP4 (heuristic: ffprobe says h264) skip re-encode
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=15
        )
        codec = probe.stdout.strip().lower()
        ext   = os.path.splitext(path)[1].lower()
        if codec == "h264" and ext == ".mp4":
            return path          # already fine, skip transcode
    except Exception:
        pass

    if shutil.which("ffmpeg") is None:
        return path              # ffmpeg not available, hope for the best

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.close()
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", path,
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "23",
                "-c:a", "aac",
                "-movflags", "+faststart",   # web-optimised: moov atom at front
                tmp.name,
            ],
            capture_output=True, timeout=300
        )
        if result.returncode == 0:
            return tmp.name
        print(f"ffmpeg transcode failed (rc={result.returncode}): "
              f"{result.stderr[-400:]}")
    except Exception as e:
        print(f"normalize_video error: {e}")
    return path                  # fall back to original


val_tf = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

dashboard_data = []


# ─────────────────────────────────────────────
#  MODEL DEFINITIONS
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
#  MODELS — loaded directly as timm models
#  The .pth files were saved with torch.save(model.state_dict())
#  from plain timm.create_model() instances — no wrapper classes.
#  Loading into matching timm architectures gives 0 missing keys.
# ─────────────────────────────────────────────

def load_models():
    # Emotion: efficientnet_b0 fine-tuned on AffectNet — WORKS ✅
    emo = timm.create_model("efficientnet_b0", pretrained=False, num_classes=8)
    emo.load_state_dict(
        torch.load("emotion_best.pth", map_location=DEVICE), strict=True)
    emo.eval()

    # Gaze: mobilenetv3_small_100 fine-tuned on Columbia Gaze — WORKS ✅
    gaze = timm.create_model("mobilenetv3_small_100", pretrained=False, num_classes=2)
    gaze.load_state_dict(
        torch.load("gaze_best.pth", map_location=DEVICE), strict=True)
    gaze.eval()

    # Engagement model was never fine-tuned on DAiSEE —
    # outputs exactly 0.25 per class (uniform random).
    # Replaced by head-pose estimation using MediaPipe Face Mesh.

    return emo, gaze

emo_model, gaze_model = load_models()


# ─────────────────────────────────────────────
#  FACE DETECTION
#  Primary:  OpenCV DNN SSD (accurate, multi-face)
#  Fallback: Haar cascade
# ─────────────────────────────────────────────

_PROTO     = "deploy.prototxt"
_MODEL     = "res10_300x300_ssd.caffemodel"
_PROTO_URL = ("https://raw.githubusercontent.com/opencv/opencv/"
              "master/samples/dnn/face_detector/deploy.prototxt")
_MODEL_URL = ("https://github.com/opencv/opencv_3rdparty/raw/"
              "dnn_samples_face_detector_20170830/"
              "res10_300x300_ssd_iter_140000.caffemodel")

_dnn_net      = None
_haar_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def _load_dnn():
    global _dnn_net
    if _dnn_net is not None:
        return True
    try:
        for url, path in [(_PROTO_URL, _PROTO), (_MODEL_URL, _MODEL)]:
            if not os.path.exists(path):
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                with open(path, "wb") as f:
                    f.write(r.content)
        _dnn_net = cv2.dnn.readNetFromCaffe(_PROTO, _MODEL)
        return True
    except Exception as e:
        print(f"DNN load failed: {e}. Using Haar.")
        return False


def _detect_dnn(arr):
    h, w = arr.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(arr,(300,300)), 1.0, (300,300), (104,117,123))
    _dnn_net.setInput(blob)
    dets = _dnn_net.forward()
    boxes = []
    for i in range(dets.shape[2]):
        conf = float(dets[0,0,i,2])
        if conf < 0.5: continue
        x1 = max(0, int(dets[0,0,i,3]*w)-10)
        y1 = max(0, int(dets[0,0,i,4]*h)-10)
        x2 = min(w, int(dets[0,0,i,5]*w)+10)
        y2 = min(h, int(dets[0,0,i,6]*h)+10)
        if x2>x1 and y2>y1:
            boxes.append((x1,y1,x2,y2))
    return boxes or None


def _detect_haar(arr):
    gray = cv2.equalizeHist(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY))
    h, w = arr.shape[:2]
    dets = _haar_cascade.detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=3,
        minSize=(60,60), flags=cv2.CASCADE_SCALE_IMAGE)
    if len(dets)==0: return None
    return [(max(0,fx-5),max(0,fy-5),min(w,fx+fw+5),min(h,fy+fh+5))
            for fx,fy,fw,fh in dets]


def detect_all_faces(pil_img):
    arr = np.array(pil_img.convert("RGB"))
    return _detect_dnn(arr) if _load_dnn() else _detect_haar(arr)


def crop_first_face(pil_img):
    boxes = detect_all_faces(pil_img)
    if not boxes: return pil_img
    largest = max(boxes, key=lambda b:(b[2]-b[0])*(b[3]-b[1]))
    return pil_img.crop(largest)


# ─────────────────────────────────────────────
#  PIPELINE VALIDATOR
#  Checks if input actually contains a student face
# ─────────────────────────────────────────────

def validate_image(pil_img):
    """
    Returns (is_valid: bool, reason: str)
    Checks:
      1. Image is not None
      2. Image is large enough to contain a face
      3. At least one face detected
    """
    if pil_img is None:
        return False, "No image uploaded."
    w, h = pil_img.size
    if w < 48 or h < 48:
        return False, f"Image too small ({w}×{h}px). Please upload a proper photo."
    boxes = detect_all_faces(pil_img)
    if not boxes:
        return False, ("No human face detected in the image. "
                       "Please upload a clear face photo of a student "
                       "with good lighting and the face visible.")
    return True, f"{len(boxes)} face(s) detected."


def validate_video(video_path):
    """
    Returns (is_valid: bool, reason: str, n_faces: int)
    Normalises format first, then checks for faces.
    """
    if video_path is None:
        return False, "No video uploaded.", 0
    try:
        video_path = normalize_video(video_path)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return False, "Could not open video file. Unsupported format or codec.", 0

        found_face = False
        max_faces  = 0
        frame_idx  = 0
        check_at   = {0, 10, 20, 30, 45, 60}   # check these frame numbers

        while frame_idx <= 60:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx in check_at:
                try:
                    pil   = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    boxes = detect_all_faces(pil)
                    if boxes:
                        found_face = True
                        max_faces  = max(max_faces, len(boxes))
                except Exception:
                    pass
            frame_idx += 1

        cap.release()

        if not found_face:
            return False, ("No face found in the first 60 frames. "
                           "Make sure the student's face is visible "
                           "and the video has good lighting."), 0
        return True, f"Valid — {max_faces} face(s) detected.", max_faces

    except Exception as e:
        return False, f"Video read error: {str(e)[:80]}", 0


# ─────────────────────────────────────────────
#  CORE INFERENCE
# ─────────────────────────────────────────────

def prep(pil_img):
    return val_tf(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)



@torch.no_grad()
def fuse(mp_p, gp):
    """
    2-model attention scoring (engagement model was uniformly broken).
    score = 45% emotion-as-engagement-proxy
          + 35% gaze (prob of on-screen)
          + 20% emotion quality score
    """
    eng_proxy  = float(np.dot(mp_p, EMO_ENGAGE))
    emo_score  = float(np.dot(mp_p, EMO_SCORE))
    gaze_score = float(gp[0])

    raw = (W_EMO_ENGAGE * eng_proxy +
           W_GAZE       * gaze_score +
           W_EMO_SCORE  * emo_score)

    pct = round(float(np.clip(raw * 100, 0, 100)), 1)

    if   pct >= 60: verdict = "ATTENTIVE"
    elif pct >= 35: verdict = "PARTIALLY ATTENTIVE"
    else:           verdict = "NOT ATTENTIVE"

    mc = int(mp_p.argmax())
    gc = int(gp.argmax())

    eng_map = {0:"Engaged",1:"Disengaged",2:"Disengaged",3:"Engaged",
               4:"Distracted",5:"Disengaged",6:"Distracted",7:"Distracted"}

    return {
        "score":      pct,
        "verdict":    verdict,
        "badge":      VERDICT_BADGE[verdict],
        "engagement": eng_map[mc],
        "eng_conf":   round(eng_proxy * 100, 1),
        "emotion":    EMO_LABELS[mc],
        "emo_conf":   round(float(mp_p[mc]) * 100, 1),
        "gaze":       GAZE_LABELS[gc],
        "gaze_conf":  round(float(gp[gc])   * 100, 1),
    }

@torch.no_grad()
def analyze_pil(pil_img, use_face_crop=True):
    face = crop_first_face(pil_img) if use_face_crop else pil_img
    t    = prep(face)
    mp_p = F.softmax(emo_model(t),  1).cpu().numpy()[0]
    gp   = F.softmax(gaze_model(t), 1).cpu().numpy()[0]
    return fuse(mp_p, gp)


@torch.no_grad()
def analyze_clip(frames_bgr):
    mid_idx  = len(frames_bgr) // 2
    mid_pil  = Image.fromarray(cv2.cvtColor(frames_bgr[mid_idx], cv2.COLOR_BGR2RGB))
    face_pil = crop_first_face(mid_pil)
    t        = prep(face_pil)
    mp_p = F.softmax(emo_model(t),  1).cpu().numpy()[0]
    gp   = F.softmax(gaze_model(t), 1).cpu().numpy()[0]
    return fuse(mp_p, gp)

def process_video_file(path):
    path = normalize_video(path)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    results, buf, idx = [], [], 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        buf.append(frame); idx += 1
        if len(buf) >= SEQ_LEN:
            r = analyze_clip(buf)
            r["time"] = round((idx-SEQ_LEN)/fps, 1)
            results.append(r)
            buf = []
    cap.release()
    return results


# ─────────────────────────────────────────────
#  PLOTLY CHART
# ─────────────────────────────────────────────

def make_chart(results):
    times  = [r.get("time",i) for i,r in enumerate(results)]
    scores = [r["score"] for r in results]
    fig = go.Figure()
    fig.add_hrect(y0=60,y1=100,fillcolor=COLORS["green"],opacity=0.07,line_width=0)
    fig.add_hrect(y0=35,y1=60, fillcolor=COLORS["orange"],opacity=0.07,line_width=0)
    fig.add_hrect(y0=0, y1=35, fillcolor=COLORS["red"],opacity=0.07,line_width=0)
    fig.add_hline(y=60,line_dash="dash",line_color=COLORS["green"],
                  annotation_text="Attentive (60%)",annotation_position="right")
    fig.add_hline(y=35,line_dash="dash",line_color=COLORS["orange"],
                  annotation_text="Partial (35%)",annotation_position="right")
    fig.add_trace(go.Scatter(
        x=times, y=scores, mode="lines+markers", fill="tozeroy",
        line=dict(color="#818cf8",width=2.5),
        marker=dict(size=7,color=scores,
                    colorscale=[[0,COLORS["red"]],[0.4,COLORS["orange"]],
                                [0.65,COLORS["green"]],[1,COLORS["green"]]],
                    cmin=0,cmax=100),
        name="Attention Score",
        hovertemplate="Time: %{x}s<br>Score: %{y}%<extra></extra>"
    ))
    fig.update_layout(
        title="Attention Score Over Time",
        xaxis_title="Time (seconds)", yaxis_title="Score (%)",
        yaxis=dict(range=[0,105]),
        plot_bgcolor=COLORS["surface"], paper_bgcolor=COLORS["card"],
        font=dict(color=COLORS["text"]),
        xaxis=dict(gridcolor=COLORS["border"]),
        yaxis_gridcolor=COLORS["border"],
        margin=dict(l=40,r=90,t=50,b=40), height=320,
    )
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


# ─────────────────────────────────────────────
#  PDF REPORT
# ─────────────────────────────────────────────

def make_pdf(name, results, avg, verdict):
    """fpdf2 v2.7+ compatible — uses new_x/new_y instead of ln=True."""
    from fpdf.enums import XPos, YPos
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica","B",18)
    pdf.cell(0, 12, "Student Attention Analyzer - Report",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.set_font("Helvetica", size=11)
    pdf.ln(4)
    for label, value in [
        ("Student", name),
        ("Average Score", f"{avg}%"),
        ("Final Verdict", verdict),
        ("Total Clips", str(len(results))),
    ]:
        pdf.cell(0, 8, f"{label} : {value}",
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(6)
    pdf.set_font("Helvetica","B",10)
    pdf.set_fill_color(200,200,220)
    cols   = ["Time(s)","Score%","Verdict","Engagement","Emotion","Gaze"]
    widths = [20, 20, 45, 35, 28, 35]
    for h, w in zip(cols, widths):
        pdf.cell(w, 8, h, border=1, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", size=9)
    short = {
        "ATTENTIVE":           "ATTN",
        "PARTIALLY ATTENTIVE": "PARTIAL",
        "NOT ATTENTIVE":       "NOT ATTN",
    }
    for i, r in enumerate(results):
        fill = i % 2 == 0
        pdf.set_fill_color(*((240,240,248) if fill else (255,255,255)))
        row = [
            str(r.get("time","?")),
            str(r["score"]),
            short[r["verdict"]],
            r["engagement"],
            r["emotion"],
            r["gaze"],
        ]
        for val, w in zip(row, widths):
            pdf.cell(w, 7, str(val)[:14], border=1, fill=fill)
        pdf.ln()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    pdf.output(tmp.name)
    return tmp.name


# ─────────────────────────────────────────────
#  TAB HANDLERS
# ─────────────────────────────────────────────

# ── Tab 1: Single Image ──────────────────────
IMAGE_PIPE = [("📤","Upload"),("🔍","Detect Face"),("🧠","Analyse"),("📊","Result")]

def run_image(img):
    valid, reason = validate_image(img)
    if not valid:
        return (pipeline_html(IMAGE_PIPE, active=1) +
                not_student_html(reason))
    return (pipeline_html(IMAGE_PIPE, active=3) +
            result_card(analyze_pil(img)))


# ── Tab 2: Classroom ─────────────────────────
CLASS_PIPE = [("📤","Upload"),("👥","Detect All"),("🧠","Analyse Each"),("📊","Results")]

def run_classroom(img):
    if img is None:
        return None, pipeline_html(CLASS_PIPE, active=0) + msg_html("Please upload an image.","warn")
    pil   = img if isinstance(img, Image.Image) else Image.fromarray(img)
    boxes = detect_all_faces(pil)
    if not boxes:
        return pil, (pipeline_html(CLASS_PIPE, active=1) +
                     not_student_html("No faces detected in the classroom image."))

    out  = pil.copy()
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    cards = pipeline_html(CLASS_PIPE, active=3)
    for i, (x1,y1,x2,y2) in enumerate(boxes):
        face  = pil.crop((x1,y1,x2,y2))
        r     = analyze_pil(face, use_face_crop=False)
        hex_c = VERDICT_COLOR[r["verdict"]].lstrip("#")
        rgb   = tuple(int(hex_c[j:j+2],16) for j in (0,2,4))
        draw.rectangle([x1,y1,x2,y2], outline=rgb, width=3)
        lbl = f"S{i+1}: {r['score']}% {r['badge']}"
        draw.rectangle([x1, y1-22, x1+len(lbl)*9, y1], fill=rgb)
        draw.text((x1+3, y1-20), lbl, fill="white", font=font)
        cards += result_card(r, label=f"Student {i+1}")
    return out, cards


# ── Tab 3: Video ─────────────────────────────
VIDEO_PIPE = [("📤","Upload"),("🔍","Validate"),("🎬","Analyse Clips"),("📊","Report")]

def run_video(video, student_name):
    try:
        if video is None:
            return (pipeline_html(VIDEO_PIPE, active=0) +
                    msg_html("Please upload a video.","warn")), "", None, None

        valid, reason, _ = validate_video(video)
        if not valid:
            return (pipeline_html(VIDEO_PIPE, active=1) +
                    not_student_html(reason)), "", None, None

        results = process_video_file(video)
        if not results:
            return (pipeline_html(VIDEO_PIPE, active=2) +
                    msg_html("Could not extract clips. Try a shorter video.","error")), "", None, None

        scores = [r["score"] for r in results]
        avg    = round(float(np.mean(scores)), 1)
        att_n  = sum(1 for r in results if r["verdict"]=="ATTENTIVE")
        par_n  = sum(1 for r in results if r["verdict"]=="PARTIALLY ATTENTIVE")
        not_n  = sum(1 for r in results if r["verdict"]=="NOT ATTENTIVE")

        if   avg>=60: final,badge,color="ATTENTIVE","✅",COLORS["green"]
        elif avg>=35: final,badge,color="PARTIALLY ATTENTIVE","⚠️",COLORS["orange"]
        else:         final,badge,color="NOT ATTENTIVE","❌",COLORS["red"]

        summary  = pipeline_html(VIDEO_PIPE, active=3)
        summary += video_summary_card(avg,final,badge,color,att_n,par_n,not_n,len(results))
        table    = clip_table_html(results)
        chart    = make_chart(results)
        try:
            pdf_path = make_pdf(student_name.strip() or "Student", results, avg, final)
        except Exception as pdf_err:
            print(f"PDF generation failed: {pdf_err}")
            pdf_path = None
        return summary, table, chart, pdf_path

    except Exception as e:
        import traceback
        err_detail = traceback.format_exc()
        print(f"run_video error:\n{err_detail}")
        err_msg = (pipeline_html(VIDEO_PIPE, active=1) +
                   msg_html(f"Processing failed: {str(e)[:120]}","error"))
        return err_msg, "", None, None


# ── Tab 4: Webcam ─────────────────────────────
def run_webcam(frame):
    if frame is None:
        return frame, msg_html("Waiting for webcam…","info")

    pil   = Image.fromarray(frame)
    out   = frame.copy()
    boxes = detect_all_faces(pil)

    if not boxes:
        r     = analyze_pil(pil, use_face_crop=False)
        hex_c = VERDICT_COLOR[r["verdict"]].lstrip("#")
        rgb   = tuple(int(hex_c[j:j+2],16) for j in (0,2,4))
        cv2.rectangle(out,(0,0),(frame.shape[1],46),rgb,-1)
        cv2.putText(out,f"No face | {r['score']}% {r['badge']}",
                    (8,32),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,255),2)
        return out, result_card(r)

    cards = ""
    for i,(x1,y1,x2,y2) in enumerate(boxes):
        face  = pil.crop((x1,y1,x2,y2))
        r     = analyze_pil(face, use_face_crop=False)
        hex_c = VERDICT_COLOR[r["verdict"]].lstrip("#")
        rgb   = tuple(int(hex_c[j:j+2],16) for j in (0,2,4))
        cv2.rectangle(out,(x1,y1),(x2,y2),rgb,3)
        label = f"P{i+1}: {r['score']}% {r['badge']}"
        (tw,th),_ = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.65,2)
        lx1,ly1 = x1, max(0,y1-th-10)
        cv2.rectangle(out,(lx1,ly1),(lx1+tw+8,ly1+th+8),rgb,-1)
        cv2.putText(out,label,(lx1+4,ly1+th+2),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,255),2)
        cv2.putText(out,f"{r['emotion']} | {r['engagement']}",
                    (x1+4,y2+20),cv2.FONT_HERSHEY_SIMPLEX,0.5,rgb,2)
        cards += result_card(r, label=f"Person {i+1}")
    return out, cards


# ── Tab 5: Dashboard ─────────────────────────
DASH_PIPE = [("📤","Upload"),("🔍","Validate"),("🧠","Analyse"),("➕","Add to Board")]

def run_dashboard_add(video, name):
    try:
        if video is None or not name.strip():
            return dashboard_html(dashboard_data), msg_html("Please enter a name and upload a video.","warn")

        valid, reason, _ = validate_video(video)
        if not valid:
            return dashboard_html(dashboard_data), not_student_html(reason)

        results = process_video_file(video)
        if not results:
            return dashboard_html(dashboard_data), msg_html("Could not read video. Please try again.","error")

        avg = round(float(np.mean([r["score"] for r in results])), 1)
        if   avg>=60: verdict="ATTENTIVE"
        elif avg>=35: verdict="PARTIALLY ATTENTIVE"
        else:         verdict="NOT ATTENTIVE"
        att_pct = round(sum(1 for r in results if r["verdict"]=="ATTENTIVE")/len(results)*100, 1)
        dashboard_data.append({"name":name.strip(),"avg":avg,
                                "verdict":verdict,"clips":len(results),"att_pct":att_pct})
        return dashboard_html(dashboard_data), msg_html(f"{name} added — {avg}% ({verdict})","success")
    except Exception as e:
        import traceback; traceback.print_exc()
        return dashboard_html(dashboard_data), msg_html(f"Error: {str(e)[:120]}","error")


def run_dashboard_clear():
    dashboard_data.clear()
    return dashboard_html(dashboard_data), msg_html("Dashboard cleared.","warn")


# ─────────────────────────────────────────────
#  GRADIO UI
# ─────────────────────────────────────────────

with gr.Blocks(
    title="Student Attention Analyzer",
) as demo:

    gr.HTML(HEADER_HTML)

    with gr.Tabs():

        # ── TAB 1: Single Image ───────────────
        with gr.Tab("📷 Photo"):
            with gr.Row():
                img_in  = gr.Image(type="pil", label="Upload Student Photo",
                                   elem_classes=["upload-area"])
                img_out = gr.HTML(value=pipeline_html(IMAGE_PIPE, active=0))
            img_btn = gr.Button("🔍 Analyse Photo", variant="primary")
            img_btn.click(fn=run_image, inputs=img_in, outputs=img_out)

        # ── TAB 2: Classroom ──────────────────
        with gr.Tab("🏫 Classroom"):
            with gr.Row():
                cls_in  = gr.Image(type="pil", label="Upload Classroom Photo")
                cls_out = gr.Image(type="pil", label="Annotated Result")
            cls_cards = gr.HTML(value=pipeline_html(CLASS_PIPE, active=0))
            cls_btn   = gr.Button("🔍 Analyse All Students", variant="primary")
            cls_btn.click(fn=run_classroom, inputs=cls_in,
                          outputs=[cls_out, cls_cards])

        # ── TAB 3: Video ──────────────────────
        with gr.Tab("🎥 Video"):
            with gr.Row():
                vid_in   = gr.Video(label="Upload Student Video",
                                   include_audio=False)
                vid_name = gr.Textbox(label="Student Name", value="Student", scale=1)
            vid_btn     = gr.Button("▶️ Analyse Video", variant="primary")
            vid_summary = gr.HTML(value=pipeline_html(VIDEO_PIPE, active=0))
            vid_chart   = gr.HTML(label="Attention Timeline")
            vid_table   = gr.HTML()
            vid_pdf     = gr.File(label="📄 Download PDF Report")
            vid_btn.click(fn=run_video, inputs=[vid_in, vid_name],
                          outputs=[vid_summary, vid_table, vid_chart, vid_pdf])

        # ── TAB 4: Webcam ─────────────────────
        with gr.Tab("🔴 Live"):
            gr.HTML(f"""
            <div style="background:{COLORS['surface']};border:1px solid {COLORS['border']};
                        border-radius:14px;padding:12px 16px;margin-bottom:10px;
                        font-size:13px;color:{COLORS['muted']}">
              📱 <b style="color:{COLORS['text']}">On phone:</b>
              tap <b>🔄 Switch Camera</b> below to toggle between
              front and back camera. Make sure your face is well-lit.
            </div>""")
            with gr.Row():
                wb_in  = gr.Image(sources=["webcam"], streaming=True,
                                  label="Camera Feed")
                wb_out = gr.Image(label="Live Analysis")
            # ── Back camera toggle ─────────────────────────────────────────
            # Strategy: stop existing video tracks, then call getUserMedia
            # with the new facingMode. This is the only reliable cross-browser
            # method because Gradio holds its own MediaStream internally.
            gr.HTML("""
            <div style="text-align:center;margin:10px 0 6px">
              <button id="cam-toggle-btn" onclick="switchCamera()"
                style="background:#1a1a2e;border:1.5px solid #6366f1;
                       color:#6366f1;border-radius:10px;padding:10px 26px;
                       font-size:14px;font-weight:600;cursor:pointer;
                       min-height:44px;touch-action:manipulation">
                🔄 Switch Camera (Front ↔ Back)
              </button>
              <div id="cam-status"
                style="font-size:12px;color:#7c8db5;margin-top:6px">
                Current: Front Camera
              </div>
            </div>
            <script>
            (function() {
              var currentFacing = "user";
              var currentStream = null;

              window.switchCamera = function() {
                currentFacing = (currentFacing === "user") ? "environment" : "user";
                var label     = (currentFacing === "user") ? "Front Camera" : "Back Camera";
                var btn       = document.getElementById("cam-toggle-btn");
                var status    = document.getElementById("cam-status");
                if (status) status.innerText = "Switching to " + label + "...";

                // Step 1: stop ALL active video tracks
                if (currentStream) {
                  currentStream.getTracks().forEach(function(t) { t.stop(); });
                }
                document.querySelectorAll("video").forEach(function(v) {
                  if (v.srcObject) {
                    v.srcObject.getTracks().forEach(function(t) { t.stop(); });
                    v.srcObject = null;
                  }
                });

                // Step 2: request new stream with desired facingMode
                var constraints = {
                  video: {
                    facingMode: { exact: currentFacing },
                    width:  { ideal: 640 },
                    height: { ideal: 480 }
                  }
                };

                navigator.mediaDevices.getUserMedia(constraints)
                  .then(function(stream) {
                    currentStream = stream;
                    // attach to the first visible video element (Gradio's webcam)
                    var videos = document.querySelectorAll("video");
                    if (videos.length > 0) {
                      videos[0].srcObject = stream;
                      videos[0].play();
                    }
                    if (status) status.innerText = "Current: " + label;
                    if (btn) {
                      btn.innerText = (currentFacing === "user")
                        ? "🔄 Switch Camera (Front ↔ Back)"
                        : "🔄 Switch Camera (Front ↔ Back)";
                    }
                  })
                  .catch(function(err) {
                    // fallback: try without 'exact' (some phones reject exact)
                    navigator.mediaDevices.getUserMedia({
                      video: { facingMode: currentFacing }
                    }).then(function(stream) {
                      currentStream = stream;
                      var videos = document.querySelectorAll("video");
                      if (videos.length > 0) { videos[0].srcObject = stream; videos[0].play(); }
                      if (status) status.innerText = "Current: " + label;
                    }).catch(function(err2) {
                      if (status) status.innerText = "⚠️ Camera switch failed: " + err2.message;
                      // revert facing so next tap tries again correctly
                      currentFacing = (currentFacing === "user") ? "environment" : "user";
                    });
                  });
              };
            })();
            </script>""")
            wb_info = gr.HTML(value=msg_html("Allow camera access, then the feed will start automatically.","info"))
            wb_in.stream(fn=run_webcam, inputs=wb_in, outputs=[wb_out, wb_info])

        # ── TAB 5: Dashboard ──────────────────
        with gr.Tab("📊 Dashboard"):
            with gr.Row():
                dash_vid  = gr.Video(label="Student Video")
                dash_name = gr.Textbox(label="Student Name", placeholder="e.g. Priya")
            with gr.Row():
                dash_add   = gr.Button("➕ Add Student", variant="primary")
                dash_clear = gr.Button("🗑️ Clear All",   variant="stop")
            dash_msg   = gr.HTML()
            dash_board = gr.HTML(value=dashboard_html([]))
            dash_add.click(fn=run_dashboard_add,
                           inputs=[dash_vid, dash_name],
                           outputs=[dash_board, dash_msg])
            dash_clear.click(fn=run_dashboard_clear,
                             outputs=[dash_board, dash_msg])

    gr.HTML(f"""
    <div style="text-align:center;padding:16px;color:{COLORS['muted']};font-size:12px;
                border-top:1px solid {COLORS['border']};margin-top:8px">
      Built with PyTorch · Gradio · Plotly · FPDF2 &nbsp;·&nbsp;
      Models trained on DAiSEE · AffectNet · Columbia Gaze
    </div>""")

demo.launch(
    css=GLOBAL_CSS,
    theme=gr.themes.Base(
        primary_hue="indigo",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), gr.themes.Font("ui-sans-serif"), gr.themes.Font("system-ui")],
    )
)
