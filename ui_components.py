"""
ui_components.py
────────────────
All HTML, CSS, and UI building blocks for Student Attention Analyzer.
Mobile-first, responsive design. Dark theme with glassmorphism accents.
Imported by app.py — never run directly.
"""

# ── Palette ───────────────────────────────────────────────────────────────────
COLORS = {
    "bg":        "#0f0f1a",
    "surface":   "#1a1a2e",
    "card":      "#16213e",
    "border":    "#2a2a4a",
    "text":      "#e2e8f0",
    "muted":     "#7c8db5",
    "accent":    "#6366f1",
    "green":     "#22c55e",
    "orange":    "#f59e0b",
    "red":       "#ef4444",
    "green_dim": "#14532d",
    "orange_dim":"#78350f",
    "red_dim":   "#7f1d1d",
}

VERDICT_COLOR = {
    "ATTENTIVE":           COLORS["green"],
    "PARTIALLY ATTENTIVE": COLORS["orange"],
    "NOT ATTENTIVE":       COLORS["red"],
}
VERDICT_BG = {
    "ATTENTIVE":           COLORS["green_dim"],
    "PARTIALLY ATTENTIVE": COLORS["orange_dim"],
    "NOT ATTENTIVE":       COLORS["red_dim"],
}
VERDICT_BADGE = {
    "ATTENTIVE":           "✅",
    "PARTIALLY ATTENTIVE": "⚠️",
    "NOT ATTENTIVE":       "❌",
}


# ── Global CSS injected once into the Gradio page ─────────────────────────────
GLOBAL_CSS = """
/* ── Reset & base ─────────────────────── */
* { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
button, input, select, textarea { touch-action: manipulation; }
body, .gradio-container {
    background: #0f0f1a !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
    color: #e2e8f0 !important;
}
/* ── Hide Gradio branding ─────────────── */
footer { display: none !important; }
.gradio-container > .main > .wrap > .panel:last-child { display: none; }
/* ── Tabs ─────────────────────────────── */
.tab-nav button {
    background: #1a1a2e !important;
    color: #7c8db5 !important;
    border: 1px solid #2a2a4a !important;
    border-radius: 10px 10px 0 0 !important;
    font-size: 13px !important;
    padding: 10px 16px !important;
    font-weight: 500 !important;
    transition: all 0.2s !important;
}
.tab-nav button.selected {
    background: #6366f1 !important;
    color: #fff !important;
    border-color: #6366f1 !important;
}
.tab-nav button:hover:not(.selected) {
    background: #2a2a4a !important;
    color: #e2e8f0 !important;
}
/* ── Inputs ───────────────────────────── */
input, textarea, select {
    background: #1a1a2e !important;
    border: 1px solid #2a2a4a !important;
    color: #e2e8f0 !important;
    border-radius: 10px !important;
}
input:focus, textarea:focus {
    border-color: #6366f1 !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.15) !important;
}
/* ── Upload zones ─────────────────────── */
.upload-container, .image-container {
    background: #1a1a2e !important;
    border: 2px dashed #2a2a4a !important;
    border-radius: 16px !important;
}
.upload-container:hover {
    border-color: #6366f1 !important;
    background: #1e1e35 !important;
}
/* ── Primary button ───────────────────── */
.primary-btn, button.primary {
    min-height: 44px !important;
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 12px 28px !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 15px rgba(99,102,241,0.3) !important;
    width: 100% !important;
}
.primary-btn:hover, button.primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,0.45) !important;
}
/* ── Stop/clear button ────────────────── */
button.stop {
    background: #1a1a2e !important;
    color: #ef4444 !important;
    border: 1px solid #ef4444 !important;
    border-radius: 12px !important;
}
/* ── Panel/card ───────────────────────── */
.gr-panel, .panel {
    background: #16213e !important;
    border: 1px solid #2a2a4a !important;
    border-radius: 16px !important;
}
/* ── Scrollbars ───────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0f0f1a; }
::-webkit-scrollbar-thumb { background: #2a2a4a; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #6366f1; }
/* ── Safe area for notched phones ────── */
.gradio-container {
    padding-left: env(safe-area-inset-left) !important;
    padding-right: env(safe-area-inset-right) !important;
    padding-bottom: env(safe-area-inset-bottom) !important;
}
/* ── Mobile responsive ────────────────── */
@media (max-width: 768px) {
    .tab-nav button { font-size: 11px !important; padding: 8px 10px !important; }
    .gr-row { flex-direction: column !important; }
    .gr-row > * { width: 100% !important; min-width: 100% !important; }
}
@media (max-width: 480px) {
    .tab-nav button { font-size: 10px !important; padding: 6px 7px !important; }
}
"""


# ── Header ────────────────────────────────────────────────────────────────────
HEADER_HTML = """
<div style="
    text-align:center;
    padding: 32px 16px 20px;
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border-radius: 20px;
    border: 1px solid #2a2a4a;
    margin-bottom: 4px;
">
  <div style="font-size:48px;margin-bottom:8px">🎓</div>
  <h1 style="
    margin:0;
    font-size: clamp(22px, 5vw, 36px);
    font-weight: 800;
    background: linear-gradient(135deg, #6366f1, #a78bfa, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.5px;
  ">Student Attention Analyzer</h1>
  <p style="margin:10px 0 0;color:#7c8db5;font-size:clamp(13px,2.5vw,15px)">
    AI-powered real-time student engagement detection
  </p>
</div>
"""


# ── Pipeline stepper (shown above each tab) ───────────────────────────────────
def pipeline_html(steps, active=0):
    """
    steps : list of (icon, label) tuples
    active: 0-based index of current active step
    """
    items = ""
    for i, (icon, label) in enumerate(steps):
        done    = i < active
        current = i == active
        if done:
            col  = COLORS["green"]
            bg   = COLORS["green_dim"]
            num  = "✓"
        elif current:
            col  = COLORS["accent"]
            bg   = "#1e1e45"
            num  = str(i + 1)
        else:
            col  = COLORS["muted"]
            bg   = COLORS["surface"]
            num  = str(i + 1)

        connector = (
            f'<div style="flex:1;height:2px;background:'
            f'{"linear-gradient(90deg,"+COLORS["green"]+","+COLORS["accent"]+")" if done else COLORS["border"]}'
            f';margin:0 4px;align-self:center;min-width:12px"></div>'
            if i < len(steps) - 1 else ""
        )
        items += f"""
        <div style="display:flex;align-items:center;flex:1;min-width:0">
          <div style="display:flex;flex-direction:column;align-items:center;gap:4px;flex:1">
            <div style="
              width:34px;height:34px;border-radius:50%;
              background:{bg};border:2px solid {col};
              display:flex;align-items:center;justify-content:center;
              font-size:13px;font-weight:700;color:{col};flex-shrink:0
            ">{num}</div>
            <span style="font-size:10px;color:{col};text-align:center;
                         white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
                         max-width:70px">{icon} {label}</span>
          </div>
          {connector}
        </div>"""

    return f"""
    <div style="
        background:{COLORS['surface']};
        border:1px solid {COLORS['border']};
        border-radius:14px;
        padding:14px 16px 10px;
        margin-bottom:14px;
        overflow-x:auto;
    ">
      <div style="display:flex;align-items:flex-start;min-width:280px">
        {items}
      </div>
    </div>"""


# ── "Not a student" warning ───────────────────────────────────────────────────
def not_student_html(reason="No face detected in the uploaded content."):
    return f"""
    <div style="
        background:#2d1b1b;
        border:1.5px solid {COLORS['red']};
        border-radius:14px;
        padding:20px;
        text-align:center;
        margin:8px 0;
    ">
      <div style="font-size:36px;margin-bottom:8px">🚫</div>
      <div style="font-size:17px;font-weight:700;color:{COLORS['red']};margin-bottom:6px">
        Not a Valid Student Input
      </div>
      <div style="font-size:14px;color:#fca5a5">{reason}</div>
      <div style="font-size:13px;color:{COLORS['muted']};margin-top:10px">
        Please upload a clear photo or video showing a student's face.
      </div>
    </div>"""


# ── Result card ───────────────────────────────────────────────────────────────
def result_card(r, label=None):
    color  = VERDICT_COLOR[r["verdict"]]
    bg     = VERDICT_BG[r["verdict"]]
    score  = r["score"]
    pct    = int(score)
    title  = f"<div style='font-size:12px;color:{COLORS['muted']};margin-bottom:6px;font-weight:600'>{label}</div>" if label else ""

    # Gauge arc using SVG
    radius  = 40
    circum  = 2 * 3.14159 * radius
    dash    = circum * pct / 100
    gap     = circum - dash

    gauge = f"""
    <svg width="110" height="70" viewBox="0 0 110 70" style="display:block;margin:0 auto 8px">
      <circle cx="55" cy="60" r="{radius}" fill="none" stroke="{COLORS['border']}"
              stroke-width="8" stroke-dasharray="{circum/2} {circum/2}"
              stroke-dashoffset="{-circum/4}" stroke-linecap="round"/>
      <circle cx="55" cy="60" r="{radius}" fill="none" stroke="{color}"
              stroke-width="8"
              stroke-dasharray="{dash/2} {circum - dash/2}"
              stroke-dashoffset="{-circum/4}"
              stroke-linecap="round"
              style="transition:stroke-dasharray 0.6s ease"/>
      <text x="55" y="58" text-anchor="middle" fill="{color}"
            font-size="16" font-weight="800">{pct}%</text>
    </svg>"""

    rows = "".join([
        f"""<tr style="border-bottom:1px solid {COLORS['border']}">
          <td style="padding:8px 10px;color:{COLORS['muted']};font-size:13px;white-space:nowrap">{icon} {key}</td>
          <td style="padding:8px 10px;color:{val_color};font-weight:600;font-size:13px">{val}</td>
          <td style="padding:8px 10px;color:{COLORS['muted']};font-size:12px">{conf}%</td>
        </tr>"""
        for icon, key, val, val_color, conf in [
            ("🧠", "Engagement", r["engagement"], "#a78bfa", r["eng_conf"]),
            ("😊", "Emotion",    r["emotion"],    "#38bdf8", r["emo_conf"]),
            ("👁️", "Gaze",       r["gaze"],       "#fb923c", r["gaze_conf"]),
        ]
    ])

    return f"""
    <div style="
        background:{COLORS['card']};
        border:1px solid {COLORS['border']};
        border-radius:16px;
        padding:18px;
        margin-bottom:12px;
        box-shadow:0 4px 24px rgba(0,0,0,0.3);
    ">
      {title}
      {gauge}
      <div style="
          background:{bg};
          border:1px solid {color}40;
          border-radius:10px;
          padding:10px 14px;
          text-align:center;
          margin-bottom:12px;
      ">
        <span style="font-size:20px;font-weight:800;color:{color}">
          {r['badge']} {r['verdict']}
        </span>
      </div>
      <table style="width:100%;border-collapse:collapse">
        {rows}
      </table>
    </div>"""


# ── Video summary card ────────────────────────────────────────────────────────
def video_summary_card(avg, final, badge, color, att_n, par_n, not_n, n_clips):
    bg = VERDICT_BG[final]
    return f"""
    <div style="
        background:{COLORS['card']};
        border:1px solid {COLORS['border']};
        border-radius:16px;
        padding:20px;
        margin-bottom:12px;
        box-shadow:0 4px 24px rgba(0,0,0,0.3);
    ">
      <div style="font-size:13px;color:{COLORS['muted']};margin-bottom:8px;font-weight:600">
        OVERALL RESULT
      </div>
      <div style="
          background:{bg};border:1px solid {color}40;border-radius:12px;
          padding:14px;text-align:center;margin-bottom:16px
      ">
        <div style="font-size:26px;font-weight:800;color:{color}">
          {badge} {final}
        </div>
        <div style="font-size:14px;color:{color}99;margin-top:4px">
          Average Score: {avg}%
        </div>
      </div>
      <div style="background:{COLORS['border']};border-radius:8px;height:10px;
                  margin-bottom:16px;overflow:hidden">
        <div style="background:linear-gradient(90deg,{COLORS['red']},{COLORS['orange']},{COLORS['green']});
                    width:{int(avg)}%;height:100%;border-radius:8px;
                    transition:width 0.8s ease"></div>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(100px,1fr));gap:10px">
        {_stat_pill("✅","Attentive",att_n,COLORS["green"])}
        {_stat_pill("⚠️","Partial",par_n,COLORS["orange"])}
        {_stat_pill("❌","Not Attentive",not_n,COLORS["red"])}
        {_stat_pill("📊","Total Clips",n_clips,COLORS["muted"])}
      </div>
    </div>"""


def _stat_pill(icon, label, value, color):
    return f"""
    <div style="background:{COLORS['surface']};border:1px solid {COLORS['border']};
                border-radius:10px;padding:10px;text-align:center">
      <div style="font-size:18px">{icon}</div>
      <div style="font-size:18px;font-weight:700;color:{color}">{value}</div>
      <div style="font-size:10px;color:{COLORS['muted']}">{label}</div>
    </div>"""


# ── Clip table ────────────────────────────────────────────────────────────────
def clip_table_html(results):
    sym = {"ATTENTIVE":"✅","PARTIALLY ATTENTIVE":"⚠️","NOT ATTENTIVE":"❌"}
    rows = ""
    for i, r in enumerate(results):
        c = COLORS["surface"] if i % 2 == 0 else COLORS["card"]
        col = VERDICT_COLOR[r["verdict"]]
        rows += f"""
        <tr style="background:{c}">
          <td style="padding:8px 10px;color:{COLORS['muted']};font-size:12px">{r.get('time','—')}s</td>
          <td style="padding:8px 10px;color:{col};font-weight:700">{r['score']}%</td>
          <td style="padding:8px 10px;font-size:12px">{sym[r['verdict']]} {r['verdict']}</td>
          <td style="padding:8px 10px;color:#a78bfa;font-size:12px">{r['engagement']}</td>
          <td style="padding:8px 10px;color:#38bdf8;font-size:12px">{r['emotion']}</td>
          <td style="padding:8px 10px;color:#fb923c;font-size:12px">{r['gaze']}</td>
        </tr>"""
    return f"""
    <div style="overflow-x:auto;border-radius:14px;border:1px solid {COLORS['border']}">
      <table style="width:100%;border-collapse:collapse;min-width:480px">
        <thead>
          <tr style="background:{COLORS['surface']}">
            <th style="padding:10px;text-align:left;font-size:12px;color:{COLORS['muted']}">Time</th>
            <th style="padding:10px;text-align:left;font-size:12px;color:{COLORS['muted']}">Score</th>
            <th style="padding:10px;text-align:left;font-size:12px;color:{COLORS['muted']}">Verdict</th>
            <th style="padding:10px;text-align:left;font-size:12px;color:{COLORS['muted']}">Engagement</th>
            <th style="padding:10px;text-align:left;font-size:12px;color:{COLORS['muted']}">Emotion</th>
            <th style="padding:10px;text-align:left;font-size:12px;color:{COLORS['muted']}">Gaze</th>
          </tr>
        </thead>
        <tbody>{rows}</tbody>
      </table>
    </div>"""


# ── Dashboard leaderboard ─────────────────────────────────────────────────────
def dashboard_html(data):
    if not data:
        return f"""
        <div style="background:{COLORS['surface']};border:1px solid {COLORS['border']};
                    border-radius:16px;padding:40px;text-align:center">
          <div style="font-size:40px;margin-bottom:12px">📋</div>
          <div style="color:{COLORS['muted']};font-size:15px">
            No students added yet.<br>Upload a video and enter a name to get started.
          </div>
        </div>"""

    ranked = sorted(data, key=lambda x: x["avg"], reverse=True)
    cards  = ""
    medals = ["🥇","🥈","🥉"]
    for i, s in enumerate(ranked):
        medal = medals[i] if i < 3 else f"#{i+1}"
        color = VERDICT_COLOR[s["verdict"]]
        bg    = VERDICT_BG[s["verdict"]]
        cards += f"""
        <div style="
            background:{COLORS['card']};
            border:1px solid {COLORS['border']};
            border-radius:14px;
            padding:14px 16px;
            display:flex;
            align-items:center;
            gap:14px;
            margin-bottom:10px;
        ">
          <div style="font-size:28px;min-width:36px;text-align:center">{medal}</div>
          <div style="flex:1;min-width:0">
            <div style="font-weight:700;font-size:15px;color:{COLORS['text']};
                        white-space:nowrap;overflow:hidden;text-overflow:ellipsis">
              {s['name']}
            </div>
            <div style="background:{COLORS['border']};border-radius:6px;height:8px;
                        margin:6px 0 4px;overflow:hidden">
              <div style="background:{color};width:{int(s['avg'])}%;height:100%;
                          border-radius:6px;transition:width 0.6s"></div>
            </div>
            <div style="font-size:11px;color:{COLORS['muted']}">
              {s['att_pct']}% attentive · {s['clips']} clips
            </div>
          </div>
          <div style="text-align:right;min-width:80px">
            <div style="font-size:20px;font-weight:800;color:{color}">{s['avg']}%</div>
            <div style="
                background:{bg};border:1px solid {color}50;
                border-radius:6px;padding:2px 8px;
                font-size:11px;font-weight:600;color:{color};
                margin-top:4px;white-space:nowrap
            ">{s['verdict'].replace('PARTIALLY ','PART. ')}</div>
          </div>
        </div>"""

    return f"""
    <div style="background:{COLORS['surface']};border:1px solid {COLORS['border']};
                border-radius:16px;padding:16px">
      <div style="font-size:16px;font-weight:700;color:{COLORS['text']};
                  margin-bottom:14px;display:flex;align-items:center;gap:8px">
        📊 Class Leaderboard
        <span style="background:{COLORS['accent']};color:#fff;border-radius:20px;
                     padding:2px 10px;font-size:12px">{len(ranked)} students</span>
      </div>
      {cards}
    </div>"""


# ── Status / message pills ────────────────────────────────────────────────────
def msg_html(text, kind="success"):
    color = {"success": COLORS["green"],
             "warn":    COLORS["orange"],
             "error":   COLORS["red"],
             "info":    COLORS["accent"]}.get(kind, COLORS["muted"])
    bg    = {"success": COLORS["green_dim"],
             "warn":    COLORS["orange_dim"],
             "error":   COLORS["red_dim"],
             "info":    "#1e1e45"}.get(kind, COLORS["surface"])
    icon  = {"success":"✅","warn":"⚠️","error":"❌","info":"ℹ️"}.get(kind,"•")
    return f"""
    <div style="background:{bg};border:1px solid {color}40;border-radius:10px;
                padding:10px 14px;font-size:13px;color:{color};margin:6px 0">
      {icon} {text}
    </div>"""
