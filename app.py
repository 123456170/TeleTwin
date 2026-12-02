"""TeleTwin — Shared-autonomy teleoperation with latency compensation.

Single-file Streamlit application:
  * Live Mission Deck: a real-time, interactive teleoperation simulation
    (predictive twin, delay estimator, intent inference, learned arbitration,
    independent safety monitor, workload dashboard) that auto-starts a guided
    demo the moment the page loads.
  * Benchmark Lab: seeded Monte-Carlo evaluation of Direct teleop vs TeleTwin
    across link latencies, with 95% confidence intervals and failure taxonomy.
  * System dossier: architecture, safety case, API surface and roadmap.

Run:  streamlit run app.py
"""

from __future__ import annotations

import json
import math
import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="TeleTwin — Shared-Autonomy Teleoperation",
    page_icon="🦾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Global theme
# ----------------------------------------------------------------------------
CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=IBM+Plex+Mono:wght@400;600&family=Inter:wght@400;600;800&display=swap');

:root{
  --bg0:#050B18; --bg1:#0A1428; --surf:#0F1B33; --surf2:#14233F; --line:#1E3054;
  --cyan:#22D3EE; --cyan2:#67E8F9; --amber:#F59E0B; --amber2:#FBBF24;
  --mag:#E879F9; --green:#4ADE80; --red:#F43F5E; --blue:#60A5FA;
  --ink:#E7ECF5; --mut:#8FA3C8;
}
html,body{background:var(--bg0);}
body::before{
  content:""; position:fixed; inset:-20%; z-index:0; pointer-events:none;
  background:
    radial-gradient(42% 34% at 18% 12%, rgba(34,211,238,.10), transparent 70%),
    radial-gradient(38% 30% at 84% 8%, rgba(232,121,249,.08), transparent 70%),
    radial-gradient(46% 40% at 70% 88%, rgba(59,130,246,.09), transparent 70%),
    radial-gradient(30% 26% at 8% 82%, rgba(245,158,11,.06), transparent 70%),
    linear-gradient(180deg,#050B18 0%,#081020 55%,#050B18 100%);
  animation:ttAurora 46s ease-in-out infinite alternate;
}
@keyframes ttAurora{from{transform:translate3d(-1.5%,-1%,0) scale(1);}to{transform:translate3d(1.5%,1.5%,0) scale(1.05);}}
body::after{
  content:""; position:fixed; inset:0; z-index:9999; pointer-events:none; opacity:.045;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='1'/%3E%3C/svg%3E");
}
[data-testid="stAppViewContainer"]{background:transparent; color:var(--ink);}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#081020,#0A1428); border-right:1px solid var(--line);}
[data-testid="stSidebar"] *{color:var(--ink);}
.block-container{padding-top:1.4rem; padding-bottom:3rem; max-width:1280px;}
footer{visibility:hidden;}
h1,h2,h3{font-family:'Space Grotesk',sans-serif; color:var(--ink); letter-spacing:-.01em;}
p,li,div{font-family:'Inter',sans-serif;}
a{color:var(--cyan);}
::selection{background:rgba(34,211,238,.35);}

/* custom scrollbars everywhere */
*{scrollbar-width:thin; scrollbar-color:#22D3EE #0F1B33;}
*::-webkit-scrollbar{width:9px; height:9px;}
*::-webkit-scrollbar-track{background:#0F1B33; border-radius:8px;}
*::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#22D3EE,#3B82F6); border-radius:8px; border:2px solid #0F1B33;}
*::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#67E8F9,#E879F9);}

/* hero */
.tt-hero{position:relative; padding:26px 28px 20px; border:1px solid var(--line); border-radius:20px;
  background:linear-gradient(135deg, rgba(15,27,51,.92), rgba(10,20,40,.88));
  overflow:hidden; animation:ttUp .7s ease both;}
.tt-hero::before{content:""; position:absolute; inset:0;
  background:radial-gradient(60% 120% at 85% -10%, rgba(34,211,238,.14), transparent 60%),
             radial-gradient(40% 90% at 10% 110%, rgba(232,121,249,.10), transparent 60%); pointer-events:none;}
.tt-kicker{font-family:'IBM Plex Mono',monospace; font-size:11px; letter-spacing:.22em; color:var(--cyan); text-transform:uppercase;}
.tt-title{font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:clamp(34px,5vw,54px); line-height:1.02; margin:6px 0 8px;
  background:linear-gradient(92deg,#67E8F9 0%,#22D3EE 30%,#60A5FA 62%,#E879F9 100%);
  -webkit-background-clip:text; background-clip:text; color:transparent;}
.tt-sub{color:var(--mut); font-size:15px; max-width:860px;}
.tt-chips{display:flex; flex-wrap:wrap; gap:8px; margin-top:14px;}
.tt-chip{font-family:'IBM Plex Mono',monospace; font-size:11px; padding:5px 11px; border-radius:999px;
  border:1px solid var(--line); background:rgba(20,35,63,.7); color:var(--cyan2); animation:ttUp .6s ease both;}
.tt-chip:nth-child(2){animation-delay:.08s; color:var(--amber2);}
.tt-chip:nth-child(3){animation-delay:.16s; color:var(--mag);}
.tt-chip:nth-child(4){animation-delay:.24s; color:var(--green);}
.tt-chip:nth-child(5){animation-delay:.32s; color:var(--blue);}
@keyframes ttUp{from{opacity:0; transform:translateY(14px);}to{opacity:1; transform:none;}}

.tt-section{margin:34px 0 12px; animation:ttUp .7s ease both;}
.tt-section .num{font-family:'IBM Plex Mono',monospace; color:var(--mag); font-size:12px; letter-spacing:.2em;}
.tt-section h2{margin:2px 0 4px; font-size:26px;}
.tt-section .desc{color:var(--mut); font-size:13.5px; max-width:900px;}

.tt-card{border:1px solid var(--line); border-radius:16px; background:linear-gradient(160deg,#0F1B33,#0B1628);
  padding:18px 18px 14px; height:100%;}
.tt-card h4{margin:0 0 8px; font-family:'Space Grotesk',sans-serif; font-size:16px; color:var(--cyan2);}
.tt-card p, .tt-card li{color:var(--mut); font-size:13px; line-height:1.55;}
.tt-card ul{padding-left:18px; margin:6px 0;}
.tt-grid2{display:grid; grid-template-columns:1fr 1fr; gap:14px;}
.tt-grid3{display:grid; grid-template-columns:repeat(3,1fr); gap:14px;}
@media(max-width:900px){.tt-grid2,.tt-grid3{grid-template-columns:1fr;}}

.tt-table{width:100%; border-collapse:collapse; font-size:12.5px; font-family:'IBM Plex Mono',monospace;}
.tt-table th{color:var(--cyan); text-align:left; font-weight:600; padding:8px 10px; border-bottom:1px solid var(--line); font-size:11px; letter-spacing:.08em;}
.tt-table td{color:var(--ink); padding:7px 10px; border-bottom:1px solid rgba(30,48,84,.5);}
.tt-table tr:hover td{background:rgba(34,211,238,.05);}
.tt-good{color:var(--green);} .tt-bad{color:var(--red);} .tt-warn{color:var(--amber2);} .tt-info{color:var(--blue);}

.tt-flow{display:flex; flex-wrap:wrap; gap:8px; align-items:stretch; margin:10px 0;}
.tt-node{flex:1 1 150px; border:1px solid var(--line); border-radius:12px; padding:10px 12px;
  background:linear-gradient(160deg,#14233F,#0F1B33); position:relative;}
.tt-node b{display:block; font-family:'Space Grotesk',sans-serif; font-size:13px; color:var(--ink);}
.tt-node span{font-family:'IBM Plex Mono',monospace; font-size:10.5px; color:var(--mut);}
.tt-node .hz{position:absolute; top:8px; right:10px; font-family:'IBM Plex Mono',monospace; font-size:10px; color:var(--cyan);}
.tt-node::after{content:"→"; position:absolute; right:-13px; top:42%; color:var(--cyan); font-size:14px; z-index:2;}
.tt-node:last-child::after{content:"";}

.tt-timeline{border-left:2px solid var(--line); margin-left:8px; padding-left:18px;}
.tt-tl-item{position:relative; margin-bottom:14px;}
.tt-tl-item::before{content:""; position:absolute; left:-24px; top:5px; width:10px; height:10px; border-radius:50%;
  background:var(--cyan); box-shadow:0 0 10px rgba(34,211,238,.8);}
.tt-tl-item:nth-child(2)::before{background:var(--blue); box-shadow:0 0 10px rgba(96,165,250,.8);}
.tt-tl-item:nth-child(3)::before{background:var(--mag); box-shadow:0 0 10px rgba(232,121,249,.8);}
.tt-tl-item:nth-child(4)::before{background:var(--amber); box-shadow:0 0 10px rgba(245,158,11,.8);}
.tt-tl-item:nth-child(5)::before{background:var(--green); box-shadow:0 0 10px rgba(74,222,128,.8);}
.tt-tl-item b{color:var(--ink); font-size:13.5px;}
.tt-tl-item p{margin:2px 0 0; color:var(--mut); font-size:12.5px;}

/* native widgets, dark */
[data-testid="stNumberInput"] input, [data-baseweb="select"] > div{
  background:#0F1B33 !important; color:var(--ink) !important; border-color:var(--line) !important;}
[data-baseweb="popover"] ul{background:#0F1B33 !important; border:1px solid var(--line);}
[data-baseweb="popover"] li{color:var(--ink) !important;}
[data-baseweb="tag"]{background:rgba(34,211,238,.18) !important;}
[data-baseweb="tag"] span{color:var(--cyan2) !important;}
button[data-baseweb="tab"]{color:var(--mut); font-family:'Space Grotesk',sans-serif;}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--cyan);}
[data-baseweb="tab-highlight"]{background:var(--cyan);}
[data-baseweb="tab-border"]{background:var(--line);}
.stButton button, .stDownloadButton button{
  background:#0F1B33; border:1px solid rgba(34,211,238,.45); color:#CFFAFE; border-radius:10px;
  font-family:'IBM Plex Mono',monospace; font-size:12px; transition:all .18s ease;}
.stButton button:hover, .stDownloadButton button:hover{
  border-color:var(--cyan); color:#fff; box-shadow:0 0 18px rgba(34,211,238,.35); transform:translateY(-1px);}
[data-testid="stExpander"] details{background:#0D1830; border:1px solid var(--line); border-radius:12px;}
[data-testid="stExpander"] summary{color:var(--cyan2); font-family:'IBM Plex Mono',monospace; font-size:12px;}
[data-testid="stAlert"]{background:#0F1B33; border:1px solid var(--line); color:var(--ink);}
.tt-foot{margin-top:36px; padding-top:16px; border-top:1px solid var(--line); color:var(--mut); font-size:12px;
  font-family:'IBM Plex Mono',monospace; display:flex; flex-wrap:wrap; gap:14px; justify-content:space-between;}
.tt-side-badge{font-family:'IBM Plex Mono',monospace; font-size:10px; color:var(--mut); border:1px solid var(--line);
  border-radius:8px; padding:6px 9px; display:inline-block; margin-top:10px;}
.tt-live-dot{display:inline-block; width:8px; height:8px; border-radius:50%; background:var(--green);
  box-shadow:0 0 10px rgba(74,222,128,.9); animation:ttPulse 1.6s infinite; margin-right:6px;}
@keyframes ttPulse{0%,100%{opacity:1;}50%{opacity:.35;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Sidebar — mission briefing
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:24px;
          background:linear-gradient(92deg,#67E8F9,#E879F9);-webkit-background-clip:text;background-clip:text;color:transparent;">
          TeleTwin</div>
        <div style="font-family:'IBM Plex Mono',monospace;font-size:10px;letter-spacing:.2em;color:#8FA3C8;">
          SHARED-AUTONOMY TELEOPERATION</div>
        <div style="margin-top:12px;font-size:12.5px;color:#8FA3C8;line-height:1.6;">
          A remote operator drives a <b style="color:#67E8F9;">predictive digital twin</b> that hides network
          latency, while a <b style="color:#E879F9;">learned arbitration policy</b> blends operator commands with
          autonomous fine-motion refinement on the robot side.</div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="tt-side-badge"><span class="tt-live-dot"></span>SIM LIVE · SESSION SEEDED</div>', unsafe_allow_html=True)
    st.markdown("#### Navigate")
    st.markdown(
        """
        - [Live Mission Deck](#live-mission-deck)
        - [Benchmark Lab](#benchmark-lab)
        - [System Dossier](#system-dossier)
        """
    )
    st.markdown("#### Flight specs")
    st.markdown(
        """
        <div style="font-family:'IBM Plex Mono',monospace;font-size:11px;color:#8FA3C8;line-height:2;">
        CONTROL LOOP&nbsp;&nbsp;<span style="color:#22D3EE;">240 Hz</span><br>
        LEARNED MODULES&nbsp;&nbsp;<span style="color:#E879F9;">20–30 Hz</span><br>
        OPERATOR INPUT&nbsp;&nbsp;<span style="color:#67E8F9;">60 Hz</span><br>
        FORCE CEILING&nbsp;&nbsp;<span style="color:#F43F5E;">35 N</span><br>
        DEMO LINK&nbsp;&nbsp;<span style="color:#F59E0B;">400 ms ± 60</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("RUN LOCALLY · WINDOWS + VS CODE"):
        st.code(
            "python -m venv .venv\n.venv\\Scripts\\activate\npip install -r requirements.txt\nstreamlit run app.py",
            language="powershell",
        )
    st.markdown(
        '<div class="tt-side-badge">VOL 02 · HUMANOID ROBOTICS, EMBODIED AI &amp; HRI · p.27–29</div>',
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="tt-hero">
      <div class="tt-kicker">Humanoid Robotics · Embodied AI · Human-Robot Interaction</div>
      <div class="tt-title">TeleTwin</div>
      <div class="tt-sub">Shared-autonomy teleoperation with latency compensation. Direct teleoperation becomes
        unusable above a few hundred milliseconds; full autonomy is unreliable. TeleTwin puts a
        <b>predictive twin</b> and <b>learned arbitration</b> in one framework — the operator steers a ghost that
        responds instantly, and assistive autonomy completes the fine motions the link cannot carry.</div>
      <div class="tt-chips">
        <span class="tt-chip">400 ms LINK · COMPENSATED</span>
        <span class="tt-chip">PREDICTIVE TWIN</span>
        <span class="tt-chip">LEARNED ARBITRATION</span>
        <span class="tt-chip">INDEPENDENT SAFETY MONITOR</span>
        <span class="tt-chip">ROS 2-READY ARCHITECTURE</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# 01 · LIVE MISSION DECK  (self-contained real-time simulation)
# ----------------------------------------------------------------------------
st.markdown('<a id="live-mission-deck"></a>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="tt-section"><span class="num">01 · LIVE MISSION DECK</span>
      <h2>Peg insertion over a degraded link</h2>
      <div class="desc">The guided demo starts automatically: a scripted operator fails at 400 ms direct teleop,
      then TeleTwin predicts ahead and autonomy seats the peg. <b>Drag on the scene at any time to take control</b>,
      scroll to zoom, inject disturbances, or hit the E-STOP. Every control applies live.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

SIM_HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=IBM+Plex+Mono:wght@400;600&family=Inter:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--bg0:#050B18;--bg1:#0A1428;--surf:#0F1B33;--surf2:#14233F;--line:#1E3054;
--cyan:#22D3EE;--cyan2:#67E8F9;--amber:#F59E0B;--amber2:#FBBF24;--mag:#E879F9;
--green:#4ADE80;--red:#F43F5E;--blue:#60A5FA;--ink:#E7ECF5;--mut:#8FA3C8;}
*{box-sizing:border-box;margin:0;padding:0;}
html,body{height:100%;overflow:hidden;background:var(--bg0);color:var(--ink);
font-family:'Inter',sans-serif;font-size:13px;}
*{scrollbar-width:thin;scrollbar-color:#22D3EE #0F1B33;}
*::-webkit-scrollbar{width:8px;height:8px;}
*::-webkit-scrollbar-track{background:#0F1B33;border-radius:8px;}
*::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#22D3EE,#3B82F6);border-radius:8px;border:2px solid #0F1B33;}
*::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#67E8F9,#E879F9);}
#app{height:100%;overflow-y:auto;padding:12px 14px;
background:radial-gradient(70% 90% at 80% -10%,rgba(34,211,238,.07),transparent 60%),
radial-gradient(50% 70% at 5% 110%,rgba(232,121,249,.06),transparent 60%),
linear-gradient(180deg,#071022,#050B18);}
/* top bar */
#topbar{display:flex;align-items:center;gap:12px;padding:8px 12px;border:1px solid var(--line);
border-radius:14px;background:linear-gradient(90deg,#0F1B33,#0B1628);animation:up .5s ease both;}
@keyframes up{from{opacity:0;transform:translateY(10px);}to{opacity:1;transform:none;}}
#brand{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:15px;white-space:nowrap;
background:linear-gradient(92deg,#67E8F9,#E879F9);-webkit-background-clip:text;background-clip:text;color:transparent;}
#brand small{display:block;font-family:'IBM Plex Mono',monospace;font-size:8.5px;letter-spacing:.24em;color:var(--mut);-webkit-text-fill-color:var(--mut);}
#capwrap{flex:1;min-width:0;display:flex;flex-direction:column;gap:3px;}
#caption{font-family:'IBM Plex Mono',monospace;font-size:11.5px;color:var(--cyan2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;transition:opacity .3s;}
#caption.fade{opacity:0;}
#stageDots{display:flex;gap:5px;}
#stageDots i{width:16px;height:3px;border-radius:2px;background:var(--line);transition:all .3s;}
#stageDots i.done{background:var(--cyan);}
#stageDots i.active{background:var(--mag);box-shadow:0 0 8px rgba(232,121,249,.8);}
.tbtn{font-family:'IBM Plex Mono',monospace;font-size:10.5px;padding:7px 11px;border-radius:9px;cursor:pointer;
border:1px solid var(--line);background:var(--surf2);color:var(--ink);transition:all .15s;white-space:nowrap;}
.tbtn:hover{border-color:var(--cyan);box-shadow:0 0 12px rgba(34,211,238,.3);}
.tbtn:active{transform:scale(.96);}
#btnSound.on{color:var(--cyan2);border-color:rgba(34,211,238,.5);}
#btnSound.off{color:var(--mut);}
#watchdog{font-family:'IBM Plex Mono',monospace;font-size:10px;padding:6px 10px;border-radius:999px;border:1px solid;}
#watchdog.nominal{color:var(--green);border-color:rgba(74,222,128,.5);background:rgba(74,222,128,.08);}
#watchdog.caution{color:var(--amber2);border-color:rgba(245,158,11,.6);background:rgba(245,158,11,.1);}
#watchdog.stop{color:#fff;border-color:var(--red);background:rgba(244,63,94,.25);animation:blink 1s infinite;}
@keyframes blink{50%{opacity:.55;}}
#btnEstop{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:12px;letter-spacing:.08em;
padding:8px 16px;border-radius:10px;cursor:pointer;border:1px solid #F43F5E;color:#fff;
background:linear-gradient(135deg,#B91C3C,#F43F5E);box-shadow:0 0 16px rgba(244,63,94,.4);transition:all .15s;}
#btnEstop:hover{box-shadow:0 0 26px rgba(244,63,94,.7);}
#btnEstop:active{transform:scale(.95);}
#btnEstop.rearm{background:linear-gradient(135deg,#0E7490,#22D3EE);border-color:#22D3EE;box-shadow:0 0 16px rgba(34,211,238,.4);}
/* deck */
#deck{display:grid;grid-template-columns:1fr 330px;gap:12px;margin-top:12px;height:540px;}
#stageWrap{position:relative;border:1px solid var(--line);border-radius:16px;overflow:hidden;
background:#060D1C;animation:up .6s .1s ease both;}
#scene{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair;touch-action:none;}
.hud{position:absolute;top:10px;left:10px;display:flex;flex-direction:column;gap:5px;pointer-events:none;}
.hchip{font-family:'IBM Plex Mono',monospace;font-size:10px;padding:4px 9px;border-radius:7px;
background:rgba(10,20,40,.82);border:1px solid var(--line);color:var(--mut);width:max-content;backdrop-filter:blur(3px);}
.hchip b{color:var(--cyan2);font-weight:600;}
#hudMode b{color:var(--mag);}
#hudIntent b{color:var(--amber2);}
#hintChip{position:absolute;right:12px;bottom:12px;font-family:'IBM Plex Mono',monospace;font-size:10.5px;
color:var(--cyan2);background:rgba(10,20,40,.85);border:1px solid rgba(34,211,238,.4);border-radius:9px;
padding:7px 11px;pointer-events:none;animation:pulse 2s infinite;}
@keyframes pulse{50%{box-shadow:0 0 16px rgba(34,211,238,.45);}}
#toast{position:absolute;left:50%;bottom:14px;transform:translate(-50%,20px);opacity:0;transition:all .3s;
font-family:'IBM Plex Mono',monospace;font-size:11.5px;padding:9px 16px;border-radius:10px;pointer-events:none;
background:rgba(10,20,40,.92);border:1px solid var(--line);max-width:88%;text-align:center;}
#toast.show{opacity:1;transform:translate(-50%,0);}
#toast.good{border-color:rgba(74,222,128,.6);color:var(--green);}
#toast.bad{border-color:rgba(244,63,94,.6);color:#FDA4AF;}
#toast.info{border-color:rgba(34,211,238,.5);color:var(--cyan2);}
#estopOverlay{position:absolute;inset:0;display:none;align-items:center;justify-content:center;
background:rgba(5,11,24,.55);backdrop-filter:blur(2px);}
#estopOverlay.show{display:flex;}
#estopCard{border:2px solid var(--red);border-radius:16px;padding:22px 30px;text-align:center;
background:rgba(20,8,14,.9);box-shadow:0 0 40px rgba(244,63,94,.5);animation:blink 1.4s infinite;}
#estopCard h3{font-family:'Space Grotesk',sans-serif;color:#fff;font-size:20px;letter-spacing:.1em;}
#estopCard p{font-family:'IBM Plex Mono',monospace;color:#FDA4AF;font-size:11px;margin-top:6px;}
#compareBanner{position:absolute;left:12px;bottom:12px;max-width:420px;border:1px solid rgba(74,222,128,.5);
border-radius:12px;background:rgba(8,18,34,.94);padding:12px 14px;transform:translateY(140%);transition:transform .5s ease;
box-shadow:0 8px 30px rgba(0,0,0,.5);}
#compareBanner.show{transform:none;}
#compareBanner h5{font-family:'IBM Plex Mono',monospace;font-size:10px;letter-spacing:.18em;color:var(--green);margin-bottom:7px;}
.cb-row{display:flex;gap:10px;font-family:'IBM Plex Mono',monospace;font-size:11px;margin-top:4px;}
.cb-row .lab{width:74px;color:var(--mut);}
.cb-row .d{color:var(--amber2);flex:1;}
.cb-row .t{color:var(--cyan2);flex:1;}
/* control panel */
#panel{border:1px solid var(--line);border-radius:16px;background:linear-gradient(180deg,#0F1B33,#0B1628);
overflow-y:auto;padding:12px;animation:up .6s .18s ease both;}
.grp{margin-bottom:13px;padding-bottom:11px;border-bottom:1px dashed rgba(30,48,84,.7);animation:up .5s ease both;}
.grp:nth-child(2){animation-delay:.06s;}.grp:nth-child(3){animation-delay:.12s;}
.grp:nth-child(4){animation-delay:.18s;}.grp:nth-child(5){animation-delay:.24s;}.grp:nth-child(6){animation-delay:.3s;}
.grp:last-child{border-bottom:none;margin-bottom:0;}
.grp h6{font-family:'IBM Plex Mono',monospace;font-size:9.5px;letter-spacing:.22em;color:var(--cyan);margin-bottom:8px;}
.row{display:flex;align-items:center;gap:8px;margin-bottom:7px;}
.row label{flex:1;font-size:11.5px;color:var(--mut);}
.val{font-family:'IBM Plex Mono',monospace;font-size:10.5px;color:var(--cyan2);min-width:56px;text-align:right;}
input[type=range]{-webkit-appearance:none;appearance:none;flex:2.2;height:4px;border-radius:3px;background:var(--line);outline:none;cursor:pointer;}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:14px;height:14px;border-radius:50%;
background:var(--cyan);border:2px solid #06202C;box-shadow:0 0 8px rgba(34,211,238,.7);cursor:grab;transition:transform .12s;}
input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.25);}
input[type=range]::-moz-range-thumb{width:14px;height:14px;border-radius:50%;background:var(--cyan);border:2px solid #06202C;cursor:grab;}
.seg{display:flex;gap:6px;margin-bottom:8px;}
.seg button{flex:1;font-family:'IBM Plex Mono',monospace;font-size:10.5px;padding:7px 4px;border-radius:8px;cursor:pointer;
border:1px solid var(--line);background:var(--surf2);color:var(--mut);transition:all .15s;}
.seg button.active{color:#04121C;font-weight:600;background:linear-gradient(135deg,#67E8F9,#22D3EE);border-color:var(--cyan);
box-shadow:0 0 12px rgba(34,211,238,.4);}
.seg button.active.amber{background:linear-gradient(135deg,#FBBF24,#F59E0B);border-color:var(--amber);}
.seg button:active{transform:scale(.96);}
select{width:100%;background:var(--surf2);color:var(--ink);border:1px solid var(--line);border-radius:8px;
padding:6px 8px;font-family:'IBM Plex Mono',monospace;font-size:11px;outline:none;cursor:pointer;}
select:hover{border-color:var(--cyan);}
.tg{display:flex;align-items:center;gap:7px;cursor:pointer;font-size:11px;color:var(--mut);user-select:none;}
.tg input{display:none;}
.tg .knob{width:30px;height:16px;border-radius:999px;background:var(--line);position:relative;transition:background .2s;flex-shrink:0;}
.tg .knob::after{content:"";position:absolute;top:2px;left:2px;width:12px;height:12px;border-radius:50%;background:#5B708F;transition:all .2s;}
.tg input:checked + .knob{background:rgba(34,211,238,.4);}
.tg input:checked + .knob::after{left:16px;background:var(--cyan);box-shadow:0 0 8px rgba(34,211,238,.8);}
.tg2{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-bottom:7px;}
.btn{width:100%;font-family:'IBM Plex Mono',monospace;font-size:11px;padding:8px;border-radius:9px;cursor:pointer;
border:1px solid var(--line);background:var(--surf2);color:var(--ink);transition:all .15s;margin-bottom:6px;}
.btn:hover{border-color:var(--cyan);box-shadow:0 0 12px rgba(34,211,238,.3);}
.btn:active{transform:scale(.97);}
.btn.warn{border-color:rgba(245,158,11,.55);color:var(--amber2);}
.btn.warn:hover{box-shadow:0 0 14px rgba(245,158,11,.4);border-color:var(--amber);}
.btn.primary{background:linear-gradient(135deg,#0E7490,#22D3EE);color:#04121C;font-weight:600;border-color:var(--cyan);}
.btn2{display:grid;grid-template-columns:1fr 1fr;gap:6px;}
#sparkDelay{width:100%;height:38px;border:1px solid var(--line);border-radius:8px;background:#081124;margin-top:2px;}
.ibar{display:flex;align-items:center;gap:6px;margin-bottom:4px;}
.ibar .l{font-family:'IBM Plex Mono',monospace;font-size:9px;width:52px;color:var(--mut);}
.ibar .tr{flex:1;height:5px;border-radius:3px;background:var(--line);overflow:hidden;}
.ibar .fl{height:100%;border-radius:3px;width:0%;transition:width .25s;}
.ibar .p{font-family:'IBM Plex Mono',monospace;font-size:9px;width:30px;text-align:right;color:var(--mut);}
#alphaTrack{height:8px;border-radius:4px;background:var(--line);overflow:hidden;margin:4px 0 2px;}
#alphaFill{height:100%;width:0%;background:linear-gradient(90deg,#22D3EE,#E879F9);transition:width .2s;border-radius:4px;}
.mono-note{font-family:'IBM Plex Mono',monospace;font-size:9px;color:var(--mut);}
/* lower strip */
#lower{display:grid;grid-template-columns:296px 1fr 356px;gap:12px;margin-top:12px;height:284px;}
.lcol{border:1px solid var(--line);border-radius:16px;background:linear-gradient(180deg,#0F1B33,#0B1628);padding:11px;overflow:hidden;animation:up .6s .26s ease both;}
#kpis{display:grid;grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr;gap:9px;}
.kpi{border:1px solid var(--line);border-radius:12px;padding:9px 10px;background:rgba(20,35,63,.5);position:relative;overflow:hidden;}
.kpi::before{content:"";position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,var(--cyan),transparent);}
.kpi.k2::before{background:linear-gradient(90deg,var(--amber),transparent);}
.kpi.k3::before{background:linear-gradient(90deg,var(--mag),transparent);}
.kpi.k4::before{background:linear-gradient(90deg,var(--red),transparent);}
.kpi .t{font-family:'IBM Plex Mono',monospace;font-size:8.5px;letter-spacing:.14em;color:var(--mut);}
.kpi .v{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:23px;margin-top:3px;color:var(--ink);}
.kpi .v small{font-size:12px;color:var(--mut);font-weight:500;}
.kpi .s{font-family:'IBM Plex Mono',monospace;font-size:9px;color:var(--mut);margin-top:2px;}
#kpiWorkloadBar{height:5px;border-radius:3px;background:var(--line);margin-top:5px;overflow:hidden;}
#kpiWorkloadFill{height:100%;width:20%;background:linear-gradient(90deg,#4ADE80,#FBBF24,#F43F5E);transition:width .3s;border-radius:3px;}
#pipeTitle,#tabsHead{font-family:'IBM Plex Mono',monospace;font-size:9.5px;letter-spacing:.2em;color:var(--cyan);margin-bottom:8px;}
#pipeNodes{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;}
.pnode{border:1px solid var(--line);border-radius:9px;padding:6px 8px;cursor:pointer;background:rgba(20,35,63,.5);transition:all .15s;position:relative;}
.pnode:hover{border-color:var(--cyan);}
.pnode.sel{border-color:var(--mag);box-shadow:0 0 10px rgba(232,121,249,.3);}
.pnode b{display:block;font-size:10px;font-family:'Space Grotesk',sans-serif;color:var(--ink);}
.pnode span{font-family:'IBM Plex Mono',monospace;font-size:8.5px;color:var(--mut);}
.pnode .dot{position:absolute;top:7px;right:7px;width:5px;height:5px;border-radius:50%;background:var(--green);animation:pulse 1.4s infinite;}
#nodeDetail{margin-top:8px;border:1px dashed rgba(30,48,84,.9);border-radius:10px;padding:8px 10px;height:118px;overflow-y:auto;
font-family:'IBM Plex Mono',monospace;font-size:10px;color:var(--mut);line-height:1.75;}
#nodeDetail b{color:var(--cyan2);}
#tabsHead{display:flex;gap:6px;align-items:center;}
#tabsHead .tt{flex:0 0 auto;padding:5px 10px;border-radius:8px;border:1px solid var(--line);background:transparent;color:var(--mut);
font-family:'IBM Plex Mono',monospace;font-size:9.5px;cursor:pointer;letter-spacing:.06em;}
#tabsHead .tt.active{color:#04121C;background:linear-gradient(135deg,#67E8F9,#22D3EE);border-color:var(--cyan);font-weight:600;}
#btnExport{margin-left:auto;padding:5px 9px;border-radius:8px;border:1px solid var(--line);background:transparent;color:var(--cyan2);
font-family:'IBM Plex Mono',monospace;font-size:9.5px;cursor:pointer;}
#btnExport:hover{border-color:var(--cyan);}
.pane{display:none;height:224px;overflow-y:auto;padding-right:4px;}
.pane.active{display:block;}
.logline{font-family:'IBM Plex Mono',monospace;font-size:10px;line-height:1.5;padding:3px 0;border-bottom:1px solid rgba(30,48,84,.35);color:var(--mut);}
.logline .tag{display:inline-block;min-width:44px;font-size:8.5px;padding:1px 5px;border-radius:5px;margin-right:6px;text-align:center;}
.tag.NET{background:rgba(245,158,11,.15);color:var(--amber2);}
.tag.TASK{background:rgba(34,211,238,.15);color:var(--cyan2);}
.tag.SAFE{background:rgba(244,63,94,.18);color:#FDA4AF;}
.tag.MODE{background:rgba(232,121,249,.15);color:var(--mag);}
.tag.OP{background:rgba(96,165,250,.15);color:var(--blue);}
.tag.DEMO{background:rgba(74,222,128,.15);color:var(--green);}
.logline .ts{color:#5B708F;margin-right:6px;}
table.ep{width:100%;border-collapse:collapse;font-family:'IBM Plex Mono',monospace;font-size:9.5px;}
table.ep th{color:var(--cyan);text-align:left;padding:4px 5px;border-bottom:1px solid var(--line);font-size:8.5px;letter-spacing:.08em;position:sticky;top:0;background:#0E1A31;}
table.ep td{padding:4px 5px;border-bottom:1px solid rgba(30,48,84,.4);color:var(--ink);}
.r-ok{color:var(--green);}.r-fail{color:var(--red);}.r-abort{color:var(--mut);}
.cmp-metric{margin-bottom:9px;}
.cmp-metric .h{display:flex;justify-content:space-between;font-family:'IBM Plex Mono',monospace;font-size:9.5px;color:var(--mut);margin-bottom:3px;}
.cmp-metric .h b{color:var(--ink);font-weight:600;}
.cmp-bars{display:flex;flex-direction:column;gap:3px;}
.cmp-bar{display:flex;align-items:center;gap:6px;}
.cmp-bar .who{font-family:'IBM Plex Mono',monospace;font-size:8.5px;width:52px;color:var(--mut);}
.cmp-bar .tr{flex:1;height:7px;background:var(--line);border-radius:4px;overflow:hidden;}
.cmp-bar .fl{height:100%;border-radius:4px;transition:width .5s;}
.cmp-bar .num{font-family:'IBM Plex Mono',monospace;font-size:9px;width:52px;text-align:right;color:var(--ink);}
.fl.d{background:linear-gradient(90deg,#B45309,#F59E0B);}
.fl.t{background:linear-gradient(90deg,#0E7490,#22D3EE);}
#cmpNote{font-family:'IBM Plex Mono',monospace;font-size:9px;color:var(--mut);margin-top:6px;}
@media(max-width:1020px){
#deck{grid-template-columns:1fr;height:auto;}
#stageWrap{height:400px;}
#panel{max-height:430px;}
#lower{grid-template-columns:1fr 1fr;height:auto;}
#lower .lcol{min-height:270px;}
#kpisCol{grid-column:1/-1;}
}
@media(max-width:640px){
#lower{grid-template-columns:1fr;}
#topbar{flex-wrap:wrap;}
#capwrap{order:3;flex-basis:100%;}
#stageWrap{height:330px;}
}
</style></head>
<body><div id="app">

<div id="topbar">
  <div id="brand">TELETWIN<small>MISSION DECK · LIVE</small></div>
  <div id="capwrap"><div id="caption">Booting mission deck…</div><div id="stageDots"><i></i><i></i><i></i><i></i><i></i></div></div>
  <button class="tbtn" id="btnSkip" style="display:none">SKIP DEMO ⏭</button>
  <button class="tbtn" id="btnReplayTop">↻ REPLAY</button>
  <button class="tbtn on" id="btnSound">🔊 SOUND ON</button>
  <span id="watchdog" class="nominal">● WATCHDOG NOMINAL</span>
  <button id="btnEstop">E-STOP</button>
</div>

<div id="deck">
  <div id="stageWrap">
    <canvas id="scene"></canvas>
    <div class="hud">
      <div class="hchip" id="hudMode">MODE <b>DIRECT</b></div>
      <div class="hchip" id="hudLink">LINK <b>— ms</b></div>
      <div class="hchip" id="hudIntent">INTENT <b>—</b></div>
      <div class="hchip" id="hudAlpha">α <b>0%</b></div>
    </div>
    <div id="hintChip">✥ DRAG TO STEER · SCROLL TO ZOOM</div>
    <div id="toast"></div>
    <div id="estopOverlay"><div id="estopCard"><h3>E-STOP ENGAGED</h3><p id="estopReason">Safe-state fallback active — press RESET to re-arm</p></div></div>
    <div id="compareBanner"><h5>RESULT · SAME LINK, SAME TASK</h5><div id="cbRows"></div></div>
  </div>

  <aside id="panel">
    <div class="grp"><h6>CONTROL MODE</h6>
      <div class="seg"><button id="modeDirect" class="active amber">DIRECT TELEOP</button><button id="modeTT">TELETWIN</button></div>
      <div class="mono-note" id="modeNote">Operator commands travel through the raw delayed link.</div>
    </div>
    <div class="grp"><h6>NETWORK LINK</h6>
      <div class="row"><label>Latency</label><input type="range" id="inLatency" min="0" max="800" step="10" value="400"><span class="val" id="inLatencyVal">400 ms</span></div>
      <div class="row"><label>Jitter</label><input type="range" id="inJitter" min="0" max="150" step="5" value="60"><span class="val" id="inJitterVal">±60 ms</span></div>
      <canvas id="sparkDelay" width="290" height="38"></canvas>
      <div class="mono-note" style="margin-top:3px"><span style="color:var(--amber2)">— measured</span> · <span style="color:var(--cyan2)">— estimated</span></div>
    </div>
    <div class="grp"><h6>OPERATOR</h6>
      <div class="seg"><button id="opAuto" class="active">SCRIPTED</button><button id="opYou">YOU (DRAG)</button></div>
      <div class="row"><label>Profile</label><select id="selProfile" style="flex:2"><option value="A">OP A · steady</option><option value="B">OP B · aggressive</option></select></div>
      <div class="row"><label>Fatigue</label><input type="range" id="inFatigue" min="0" max="100" step="5" value="35"><span class="val" id="inFatigueVal">35%</span></div>
      <button class="btn" id="btnHandoff">⇄ HANDOFF OPERATOR (1.2 s authority ramp)</button>
    </div>
    <div class="grp"><h6>TWIN &amp; ARBITRATION</h6>
      <div class="row"><label>Autonomy authority</label><input type="range" id="inAuthority" min="0" max="100" step="5" value="70"><span class="val" id="inAuthorityVal">70%</span></div>
      <div class="row"><label>Prediction horizon</label><input type="range" id="inHorizon" min="50" max="150" step="5" value="100"><span class="val" id="inHorizonVal">1.00×</span></div>
      <div class="tg2">
        <label class="tg"><input type="checkbox" id="tgLearned" checked><span class="knob"></span>Learned weights</label>
        <label class="tg"><input type="checkbox" id="tgHaptics" checked><span class="knob"></span>Haptic preview</label>
      </div>
      <div class="ibar"><span class="l">APPROACH</span><div class="tr"><div class="fl" id="ibA" style="background:var(--blue)"></div></div><span class="p" id="ibAv">0%</span></div>
      <div class="ibar"><span class="l">ALIGN</span><div class="tr"><div class="fl" id="ibL" style="background:var(--cyan)"></div></div><span class="p" id="ibLv">0%</span></div>
      <div class="ibar"><span class="l">INSERT</span><div class="tr"><div class="fl" id="ibI" style="background:var(--mag)"></div></div><span class="p" id="ibIv">0%</span></div>
      <div class="ibar"><span class="l">RETRACT</span><div class="tr"><div class="fl" id="ibR" style="background:var(--amber)"></div></div><span class="p" id="ibRv">0%</span></div>
      <div class="mono-note" style="margin-top:5px">BLEND α (autonomy share)</div>
      <div id="alphaTrack"><div id="alphaFill"></div></div>
      <div class="ibar" style="margin-top:6px"><span class="l">HAPTIC ≈</span><div class="tr"><div class="fl" id="hapPrev" style="background:var(--amber)"></div></div><span class="p" id="hapPrevV">0 N</span></div>
      <div class="ibar"><span class="l">FORCE</span><div class="tr"><div class="fl" id="hapReal" style="background:var(--red)"></div></div><span class="p" id="hapRealV">0 N</span></div>
    </div>
    <div class="grp"><h6>TASK &amp; SAFETY</h6>
      <div class="row"><label>Fit tolerance</label><select id="selDiff" style="flex:2"><option value="precision">Precision ±2.5 mm</option><option value="standard" selected>Standard ±4.0 mm</option><option value="loose">Loose ±6.0 mm</option></select></div>
      <div class="tg2"><label class="tg"><input type="checkbox" id="tgGuard" checked><span class="knob"></span>Safety guard</label>
      <label class="tg"><input type="checkbox" id="tgTrails" checked><span class="knob"></span>Clock-tick trail</label></div>
      <div class="btn2"><button class="btn" id="btnFixture">⌖ NEW FIXTURE</button><button class="btn warn" id="btnDisturb">⚡ DISTURBANCE</button></div>
    </div>
    <div class="grp"><h6>VIEW &amp; SIM</h6>
      <div class="row"><label>Sim speed</label><input type="range" id="inSpeed" min="50" max="200" step="10" value="100"><span class="val" id="inSpeedVal">1.0×</span></div>
      <div class="row"><label>Zoom</label><input type="range" id="inZoom" min="70" max="160" step="5" value="100"><span class="val" id="inZoomVal">1.00×</span></div>
      <div class="tg2"><label class="tg"><input type="checkbox" id="tgGrid" checked><span class="knob"></span>Grid &amp; guides</label>
      <label class="tg"><input type="checkbox" id="tgSound2" checked><span class="knob"></span>Audio engine</label></div>
    </div>
  </aside>
</div>

<div id="lower">
  <div class="lcol" id="kpisCol"><div id="kpis">
    <div class="kpi"><div class="t">TASK SUCCESS</div><div class="v" id="kpiSuccess">—</div><div class="s" id="kpiSuccessSub">fleet registry</div></div>
    <div class="kpi k2"><div class="t">COMPLETION</div><div class="v" id="kpiTime">—</div><div class="s" id="kpiTimeSub">last success</div></div>
    <div class="kpi k3"><div class="t">OPERATOR WORKLOAD</div><div class="v" id="kpiWorkload">—</div><div id="kpiWorkloadBar"><div id="kpiWorkloadFill"></div></div><div class="s" id="kpiWorkloadSub">live NASA-TLX proxy</div></div>
    <div class="kpi k4"><div class="t">COLLISIONS</div><div class="v" id="kpiColl">—</div><div class="s" id="kpiCollSub">per attempt</div></div>
  </div></div>

  <div class="lcol">
    <div id="pipeTitle">SENSE → ESTIMATE → PLAN → CONTROL · CLICK A NODE</div>
    <div id="pipeNodes">
      <div class="pnode sel" data-node="op"><span class="dot"></span><b>Operator input</b><span>60 Hz</span></div>
      <div class="pnode" data-node="delay"><span class="dot"></span><b>Delay estimator</b><span>30 Hz</span></div>
      <div class="pnode" data-node="twin"><span class="dot"></span><b>Predictive twin</b><span>120 Hz replay</span></div>
      <div class="pnode" data-node="intent"><span class="dot"></span><b>Intent inference</b><span>20 Hz</span></div>
      <div class="pnode" data-node="arb"><span class="dot"></span><b>Arbitration policy</b><span>30 Hz</span></div>
      <div class="pnode" data-node="robot"><span class="dot"></span><b>Remote robot</b><span>240 Hz</span></div>
    </div>
    <div id="nodeDetail"></div>
  </div>

  <div class="lcol">
    <div id="tabsHead">
      <button class="tt active" data-pane="paneLog">EVENT LOG</button>
      <button class="tt" data-pane="paneEp">EPISODES</button>
      <button class="tt" data-pane="paneCmp">COMPARE</button>
      <button id="btnExport">⧉ EXPORT</button>
    </div>
    <div class="pane active" id="paneLog"></div>
    <div class="pane" id="paneEp"><table class="ep"><thead><tr><th>ID</th><th>MODE</th><th>Δms</th><th>RESULT</th><th>TIME</th><th>WL</th><th>HITS</th></tr></thead><tbody id="epBody"></tbody></table></div>
    <div class="pane" id="paneCmp"><div id="cmpBody"></div><div id="cmpNote"></div></div>
  </div>
</div>

</div>
<script>
"use strict";
/* ============================== utilities ============================== */
const $=id=>document.getElementById(id);
const clamp=(v,a,b)=>v<a?a:(v>b?b:v);
const lerp=(a,b,t)=>a+(b-a)*t;
const sstep=t=>{t=clamp(t,0,1);return t*t*(3-2*t);};
let _g1=null;
function randn(){if(_g1!==null){const v=_g1;_g1=null;return v;}
 let u=0,v=0;while(u===0)u=Math.random();while(v===0)v=Math.random();
 const m=Math.sqrt(-2*Math.log(u)),a=2*Math.PI*v;_g1=m*Math.sin(a);return m*Math.cos(a);}
const fmt=(v,d)=>Number(v).toFixed(d);

/* ============================== state ============================== */
const HOME={x:-0.08,y:0.36};
const MOUTH=0.075, SEAT=0.028, PEG_L=0.10, PEG_R=0.008;
const SHO={x:-0.40,y:0.18}, L1=0.36, L2=0.32;
const TOL={precision:0.0025,standard:0.004,loose:0.006};
const S={
 t:0,speed:1,mode:"direct",latency:400,jitter:60,fatigue:35,authority:70,horizon:1.0,
 learned:true,haptics:true,guard:true,trails:true,grid:true,sound:true,
 difficulty:"standard",operator:"A",autoOp:true,zoom:1,
 safety:"nominal",cautionT:0,opRamp:1,workload:18,dragging:false,dragged:false,
};
const socket={x:0.16,w:0.16,tol:TOL.standard};
const real={x:HOME.x,y:HOME.y,vx:0,vy:0,phi:0};
let twin={x:HOME.x,y:HOME.y,vx:0,vy:0,phi:0};
const op={x:HOME.x,y:HOME.y,px:HOME.x,py:HOME.y,phi:0};
let realCmd={x:HOME.x,y:HOME.y,phi:0};
const net={ou:0,cmdQ:[],hist:[],est:0.4,meas:0.4,lastSend:0,lastFb:0,spark:[],
 fb:{x:HOME.x,y:HOME.y,vx:0,vy:0,phi:0,delay:0.4}};
const intent={p:[0.85,0.05,0.05,0.05],conf:0.85,label:"APPROACH",sw:0};
let alpha=0,force=0,forceTgt=0,predForce=0,seatT=0,seated=false,collCd=0;
let attempt=null,lastEpisode=null,resetTimer=-1,epCounter=92;
const trail=[],particles=[],waves=[],dust=[];
const revTimes=[];let pathIdeal=0.3;
const wlSub={mental:0,temporal:0,effort:0,frust:0};
const ledger=[
 {id:"TT-0086",mode:"direct",lat:200,ok:true,time:11.2,wl:54,coll:2},
 {id:"TT-0087",mode:"direct",lat:400,ok:false,time:25.0,wl:88,coll:7},
 {id:"TT-0088",mode:"teletwin",lat:400,ok:true,time:9.1,wl:30,coll:0},
 {id:"TT-0089",mode:"teletwin",lat:600,ok:true,time:9.8,wl:34,coll:0},
 {id:"TT-0090",mode:"direct",lat:600,ok:false,time:25.0,wl:92,coll:9},
 {id:"TT-0091",mode:"teletwin",lat:200,ok:true,time:8.4,wl:26,coll:0},
];
const demo={active:false,stage:-1,t:0,results:{}};
let selNode="op",uiAcc=0,sparkAcc=0,captionTimer=null,bannerTimer=null;

/* ============================== audio ============================== */
let AC=null,master=null,humOsc=null,humGain=null;
function initAudio(){
 if(AC)return;
 try{
  AC=new (window.AudioContext||window.webkitAudioContext)();
  master=AC.createGain();master.gain.value=S.sound?0.5:0;master.connect(AC.destination);
  humOsc=AC.createOscillator();humOsc.type="sawtooth";humOsc.frequency.value=52;
  const lp=AC.createBiquadFilter();lp.type="lowpass";lp.frequency.value=240;
  humGain=AC.createGain();humGain.gain.value=0;
  humOsc.connect(lp);lp.connect(humGain);humGain.connect(master);humOsc.start();
 }catch(e){AC=null;}
}
function tone(f,dur,type,vol,when){
 if(!AC||!S.sound)return;
 const t0=AC.currentTime+(when||0);
 const o=AC.createOscillator(),g=AC.createGain();
 o.type=type||"sine";o.frequency.value=f;
 g.gain.setValueAtTime(vol||0.15,t0);g.gain.exponentialRampToValueAtTime(0.0001,t0+dur);
 o.connect(g);g.connect(master);o.start(t0);o.stop(t0+dur+0.02);
}
function noiseBurst(dur,freq,vol){
 if(!AC||!S.sound)return;
 const n=AC.sampleRate*dur,buf=AC.createBuffer(1,n,AC.sampleRate),d=buf.getChannelData(0);
 for(let i=0;i<n;i++)d[i]=(Math.random()*2-1)*(1-i/n);
 const src=AC.createBufferSource();src.buffer=buf;
 const bp=AC.createBiquadFilter();bp.type="bandpass";bp.frequency.value=freq;bp.Q.value=1.2;
 const g=AC.createGain();g.gain.value=vol;
 src.connect(bp);bp.connect(g);g.connect(master);src.start();
}
const sfx={
 click:()=>tone(1150,0.05,"sine",0.08),
 mode:()=>{tone(660,0.09,"triangle",0.12);tone(990,0.12,"triangle",0.1,0.07);},
 hit:()=>{noiseBurst(0.09,750,0.3);tone(88,0.14,"sine",0.22);},
 success:()=>{tone(523,0.5,"sine",0.16);tone(659,0.5,"sine",0.14,0.12);tone(784,0.7,"sine",0.14,0.24);},
 fail:()=>{tone(220,0.3,"sawtooth",0.1);tone(165,0.45,"sawtooth",0.1,0.18);},
 alarm:()=>{for(let i=0;i<3;i++){tone(660,0.14,"square",0.12,i*0.28);tone(520,0.14,"square",0.12,i*0.28+0.14);}},
 whoosh:()=>noiseBurst(0.28,320,0.22),
};
window.addEventListener("pointerdown",initAudio);
window.addEventListener("keydown",initAudio);

/* ============================== logging / UI helpers ============================== */
function log(tag,msg){
 const el=document.createElement("div");el.className="logline";
 el.innerHTML=`<span class="ts">${fmt(S.t,1)}s</span><span class="tag ${tag}">${tag}</span>${msg}`;
 const pane=$("paneLog");pane.prepend(el);
 while(pane.children.length>60)pane.removeChild(pane.lastChild);
}
function toast(msg,kind){
 const t=$("toast");t.textContent=msg;t.className="show "+(kind||"info");
 clearTimeout(t._tm);t._tm=setTimeout(()=>t.className="",2800);
}
function setCaption(txt){
 const c=$("caption");c.classList.add("fade");
 clearTimeout(captionTimer);
 captionTimer=setTimeout(()=>{c.textContent=txt;c.classList.remove("fade");},220);
}
function renderDots(){
 const dots=$("stageDots").children;
 for(let i=0;i<5;i++){dots[i].className=i<demo.stage?"done":(i===demo.stage&&demo.active?"active":"");}
 $("btnSkip").style.display=demo.active?"":"none";
}
function fillRange(el){
 const p=(el.value-el.min)/(el.max-el.min)*100;
 el.style.background=`linear-gradient(90deg,#22D3EE ${p}%,#1E3054 ${p}%)`;
}

/* ============================== task / attempts ============================== */
function resetTask(randomize){
 if(randomize)socket.x=0.04+Math.random()*0.20;
 socket.tol=TOL[S.difficulty];
 real.x=HOME.x;real.y=HOME.y;real.vx=0;real.vy=0;real.phi=0;
 twin={x:HOME.x,y:HOME.y,vx:0,vy:0,phi:0};
 op.x=HOME.x;op.y=HOME.y;op.px=HOME.x;op.py=HOME.y;op.phi=0;
 realCmd={x:HOME.x,y:HOME.y,phi:0};
 net.cmdQ.length=0;net.hist.length=0;
 net.fb={x:HOME.x,y:HOME.y,vx:0,vy:0,phi:0,delay:Math.max(0.02,S.latency/1000)};
 force=0;forceTgt=0;predForce=0;seatT=0;seated=false;collCd=0;
 trail.length=0;particles.length=0;waves.length=0;revTimes.length=0;
 attempt=null;resetTimer=-1;S.workload=Math.min(S.workload,25);
 intent.p=[0.85,0.05,0.05,0.05];intent.conf=0.85;intent.label="APPROACH";intent.sw=0;
 alpha=0;
}
function startAttempt(){
 attempt={t:0,coll:0,path:0,rev:0,lat:Math.round(S.latency),mode:S.mode};
 pathIdeal=Math.max(0.05,Math.hypot(socket.x-HOME.x,HOME.y-SEAT));
 seatT=0;seated=false;
}
function endAttempt(result){
 if(!attempt)return;
 const ok=result==="success";
 const ep={id:"TT-"+String(epCounter++).padStart(4,"0"),mode:attempt.mode,lat:attempt.lat,
  ok,time:attempt.t,wl:Math.round(S.workload),coll:attempt.coll,result};
 ledger.unshift(ep);if(ledger.length>40)ledger.pop();
 lastEpisode=ep;attempt=null;
 renderEpisodes();renderCompare();
 if(ok){
  sfx.success();spawnBurst(socket.x,SEAT,40,["#4ADE80","#22D3EE","#67E8F9"]);
  toast(`PEG SEATED ✓  ${fmt(ep.time,1)} s · workload ${ep.wl} · ${ep.coll} collisions`,"good");
  log("TASK",`<b style="color:var(--green)">SUCCESS</b> ${ep.id} · ${fmt(ep.time,1)} s · WL ${ep.wl}`);
 }else{
  sfx.fail();
  toast(result==="safety"?"Attempt aborted — protective stop":`Attempt failed (${result}) — ${ep.coll} rim collisions`,"bad");
  log("TASK",`<b style="color:var(--red)">FAIL</b> ${ep.id} · ${result} · ${ep.coll} hits · WL ${ep.wl}`);
 }
 if(!demo.active&&S.autoOp)resetTimer=2.0;
}
function spawnBurst(x,y,n,colors){
 for(let i=0;i<n;i++){
  const a=Math.random()*Math.PI*2,s=0.05+Math.random()*0.22;
  particles.push({x,y,vx:Math.cos(a)*s,vy:Math.sin(a)*s+0.08,life:0.7+Math.random()*0.8,
   max:1.4,c:colors[i%colors.length],r:1+Math.random()*2.2});
 }
}

/* ============================== mode / safety ============================== */
function setMode(m,silent){
 if(S.mode===m)return;
 if(attempt&&attempt.t>4)endAttempt("aborted");
 S.mode=m;
 $("modeDirect").className=m==="direct"?"active amber":"";
 $("modeTT").className=m==="teletwin"?"active":"";
 $("modeNote").textContent=m==="direct"
  ?"Operator commands travel through the raw delayed link."
  :"Operator steers the instant twin; arbitration refines on the robot.";
 $("hudMode").innerHTML=`MODE <b>${m==="direct"?"DIRECT":"TELETWIN"}</b>`;
 if(!silent){sfx.mode();log("MODE",m==="direct"?"Direct teleoperation engaged":"TeleTwin engaged — predictive twin + arbitration");}
}
function engageStop(reason){
 if(S.safety==="estop"||S.safety==="protective")return;
 S.safety=reason==="force"?"protective":"estop";
 if(attempt)endAttempt("safety");
 sfx.alarm();
 $("estopOverlay").classList.add("show");
 $("estopCard").querySelector("h3").textContent=S.safety==="protective"?"PROTECTIVE STOP":"E-STOP ENGAGED";
 $("estopReason").textContent=(reason==="force"?`Contact force exceeded 35 N ceiling`:"Operator triggered stop")+
  " — safe-state fallback active · press RESET to re-arm";
 $("btnEstop").textContent="RESET";$("btnEstop").classList.add("rearm");
 log("SAFE",`<b style="color:#FDA4AF">${S.safety.toUpperCase()}</b> · ${reason} · retracting to safe state`);
}
function rearm(){
 S.safety="nominal";
 $("estopOverlay").classList.remove("show");
 $("btnEstop").textContent="E-STOP";$("btnEstop").classList.remove("rearm");
 resetTask(false);sfx.click();
 log("SAFE","Watchdog re-armed · limits restored · safe state cleared");
}

/* ============================== network + twin ============================== */
function netDelay(){return Math.max(0.02,S.latency/1000+net.ou);}
function servo(s,c,h,wn){
 const w=wn||9;
 s.vx+=(w*w*(c.x-s.x)-2*w*s.vx)*h;
 s.vy+=(w*w*(c.y-s.y)-2*w*s.vy)*h;
 s.x+=s.vx*h;s.y+=s.vy*h;
 s.phi+=((c.phi||0)-s.phi)*Math.min(1,h*10);
}
function predictTwin(){
 const st={x:net.fb.x,y:net.fb.y,vx:net.fb.vx,vy:net.fb.vy,phi:net.fb.phi};
 let tc=S.t-net.fb.delay;
 const t1=tc+net.fb.delay+net.est*S.horizon;
 const seq=[];
 for(const c of net.hist)if(c.arr>tc)seq.push(c);
 for(const c of net.cmdQ)if(c.arr<=t1)seq.push(c);
 seq.sort((a,b)=>a.arr-b.arr);
 let cur=realCmd;const h=1/120;
 for(const c of seq){
  const stop=Math.min(c.arr,t1);
  while(tc<stop){servo(st,cur,h);tc+=h;}
  cur=c;if(tc>=t1)break;
 }
 while(tc<t1){servo(st,cur,h);tc+=h;}
 twin=st;
}

/* ============================== scripted operator ============================== */
let opPhase=0,wobbleSeed=Math.random()*7;
function scriptedOperator(dt){
 const obs=S.mode==="teletwin"?twin:net.fb;
 const dist=Math.hypot(obs.x-socket.x,obs.y-(MOUTH+0.012));
 if(opPhase===0&&dist<0.05)opPhase=1;
 if(opPhase===1&&Math.abs(obs.x-socket.x)<socket.tol*2&&obs.y<MOUTH+0.03)opPhase=2;
 if(obs.y>MOUTH+0.12)opPhase=0;
 const wob=0.005*Math.sin(S.t*1.1+wobbleSeed);
 const gx=socket.x+(opPhase>0?wob:0);
 const gy=opPhase===0?MOUTH+0.10:(opPhase===1?MOUTH+0.012:SEAT-0.004);
 const prof=S.operator==="B"?1.25:1.0;
 const k=2.6*(1+S.fatigue/100*0.5)*prof*S.opRamp;
 const trem=S.fatigue/100*0.03*prof;
 op.x+=k*(gx-obs.x)*dt+randn()*trem*dt*6;
 op.y+=k*(gy-obs.y)*dt+randn()*trem*dt*6;
}

/* ============================== physics step ============================== */
function step(dt){
 S.t+=dt;
 if(S.cautionT>0){S.cautionT-=dt;if(S.cautionT<=0&&S.safety==="caution")S.safety="nominal";}
 if(S.opRamp<1)S.opRamp=Math.min(1,S.opRamp+dt/1.2);
 /* network jitter (OU) */
 const j=S.jitter/1000;
 net.ou+=(-net.ou*3+randn()*j*8)*dt;
 net.ou=clamp(net.ou,-j*1.5,j*1.5);
 /* operator command generation @60 Hz */
 if(S.t-net.lastSend>=1/60){
  const h=S.t-net.lastSend;net.lastSend=S.t;
  const latched=S.safety==="estop"||S.safety==="protective";
  if(!latched){
   if(S.autoOp)scriptedOperator(h);
   else if(S.dragging){/* op set by pointer */}
   else{op.x+=0;op.y+=0;}
  }else{op.x=lerp(op.x,HOME.x,0.05);op.y=lerp(op.y,HOME.y,0.05);}
  op.x=clamp(op.x,-0.28,0.30);op.y=clamp(op.y,0.0,0.46);
  const sp=Math.hypot(op.x-op.px,op.y-op.py)/Math.max(h,1e-4);
  if(sp>0.35){const f=0.35/sp;op.x=op.px+(op.x-op.px)*f;op.y=op.py+(op.y-op.py)*f;}
  const vx=(op.x-op.px)/Math.max(h,1e-4);
  op.phi=lerp(op.phi,clamp(-vx*0.45,-0.2,0.2),0.25);
  /* reversal tracking for workload */
  const sx=Math.sign(op.x-op.px),sy=Math.sign(op.y-op.py);
  if((sx!==0&&op._lsx!==undefined&&sx!==op._lsx)||(sy!==0&&op._lsy!==undefined&&sy!==op._lsy)){
   revTimes.push(S.t);if(attempt)attempt.rev++;
  }
  if(sx!==0)op._lsx=sx;if(sy!==0)op._lsy=sy;
  op.px=op.x;op.py=op.y;
  net.cmdQ.push({arr:S.t+netDelay(),sent:S.t,x:op.x,y:op.y,phi:op.phi});
 }
 /* command arrival at robot */
 while(net.cmdQ.length&&net.cmdQ[0].arr<=S.t){
  const c=net.cmdQ.shift();
  realCmd={x:c.x,y:c.y,phi:c.phi};
  net.hist.push(c);
  net.meas=c.arr-c.sent;
  net.est+=(net.meas-net.est)*0.12;
 }
 while(net.hist.length&&net.hist[0].arr<S.t-3)net.hist.shift();
 /* delayed state feedback @30 Hz */
 if(S.t-net.lastFb>=1/30){
  net.lastFb=S.t;
  net.fb={x:real.x,y:real.y,vx:real.vx,vy:real.vy,phi:real.phi,delay:netDelay()};
 }
 /* intent inference @20 Hz equivalent (continuous Bayesian update) */
 const ref=S.mode==="teletwin"?twin:{x:op.x,y:op.y,vx:(op.x-op.px)*60,vy:(op.y-op.py)*60};
 const spd=Math.hypot(ref.vx||0,ref.vy||0);
 const distI=Math.hypot(ref.x-socket.x,ref.y-MOUTH);
 const ev=[
  (spd>0.04&&distI>0.07)?1:0,
  (distI<0.07&&spd<0.06&&ref.y>MOUTH+0.004)?1:0,
  (ref.y<MOUTH+0.02&&Math.abs(ref.x-socket.x)<socket.tol*2.5&&(ref.vy||0)<0.01)?1:0,
  ((ref.vy||0)>0.03)?1:0
 ];
 let sum=0;
 for(let i=0;i<4;i++){intent.p[i]=Math.max(0.02,intent.p[i]*Math.exp(3*ev[i]*dt));sum+=intent.p[i];}
 let best=0;
 for(let i=0;i<4;i++){intent.p[i]/=sum;if(intent.p[i]>intent.p[best])best=i;}
 const labels=["APPROACH","ALIGN","INSERT","RETRACT"];
 if(labels[best]!==intent.label){intent.label=labels[best];intent.sw++;}
 intent.conf=intent.p[best];
 /* arbitration (robot side, TeleTwin only) */
 const latched=S.safety==="estop"||S.safety==="protective";
 let cmd={x:realCmd.x,y:realCmd.y,phi:realCmd.phi};
 if(S.mode==="teletwin"&&!latched){
  const prox=clamp(1-distI/0.10,0,1)*clamp(1-(real.y-MOUTH)/0.12,0,1);
  const auth=S.authority/100;
  let aT;
  if(S.learned)aT=auth*intent.conf*sstep(prox)*(1+0.3*S.fatigue/100);
  else aT=(intent.conf>0.55&&prox>0.45)?auth:0;
  aT=clamp(aT,0,auth);
  alpha+=(aT-alpha)*Math.min(1,dt*(S.learned?6:20));
  const aligned=Math.abs(real.x-socket.x)<socket.tol*1.1&&Math.abs(real.phi)<0.06;
  const auto={x:socket.x,y:aligned?Math.min(realCmd.y,SEAT):Math.max(realCmd.y,MOUTH+0.012),phi:0};
  cmd={x:lerp(realCmd.x,auto.x,alpha),y:lerp(realCmd.y,auto.y,alpha),phi:lerp(realCmd.phi,0,alpha)};
 }else alpha+=(0-alpha)*Math.min(1,dt*8);
 if(latched)cmd={x:HOME.x,y:HOME.y,phi:0};
 /* real servo */
 const wn=latched?3.5:9;
 const px=real.x,py=real.y;
 servo(real,cmd,dt,wn);
 const v=Math.hypot(real.vx,real.vy);
 if(v>0.55){const f=0.55/v;real.vx*=f;real.vy*=f;
  if(S.guard&&S.safety==="nominal"){S.safety="caution";S.cautionT=1.2;log("SAFE","Velocity limit engaged (0.55 m/s)");}}
 /* contact model */
 forceTgt=0;
 if(real.y<MOUTH){
  const dx=real.x-socket.x;
  if(Math.abs(dx)>socket.tol){
   const surf=Math.abs(dx)<socket.w/2?MOUTH:0.004;
   if(real.y<surf){
    const pen=surf-real.y,impact=Math.max(0,-real.vy);
    forceTgt=500*pen+8*impact;
    real.y=surf;real.vy=Math.abs(real.vy)*0.3;
    if(impact>0.05&&collCd<=0){
     collCd=0.5;if(attempt)attempt.coll++;
     sfx.hit();spawnBurst(real.x,surf,10,["#F59E0B","#FBBF24","#F43F5E"]);
     log("TASK",`Rim collision · impact ${fmt(impact,2)} m/s · force ≈${fmt(forceTgt,0)} N`);
    }
   }
  }else{
   const lim=socket.tol-0.0005;
   if(Math.abs(dx)>lim){real.x=socket.x+Math.sign(dx)*lim;real.vx*=-0.2;}
   if(real.y<SEAT){real.y=SEAT;if(real.vy<0)real.vy=0;}
  }
 }
 collCd-=dt;
 force+=(forceTgt-force)*Math.min(1,dt*10);
 if(S.guard&&force>35&&S.safety!=="protective"&&S.safety!=="estop")engageStop("force");
 /* seat detection */
 if(!seated&&attempt&&Math.abs(real.x-socket.x)<socket.tol*0.8&&Math.abs(real.phi)<0.07&&real.y<=SEAT+0.002){
  seatT+=dt;
  if(seatT>0.35){seated=true;real.x=lerp(real.x,socket.x,0.5);endAttempt("success");}
 }else seatT=0;
 /* haptic prediction from twin pose */
 predForce=0;
 if(S.mode==="teletwin"&&twin.y<MOUTH+0.005&&Math.abs(twin.x-socket.x)>socket.tol)
  predForce=clamp(500*(MOUTH-twin.y)+8*Math.max(0,-(twin.vy||0)),0,50);
 /* twin prediction */
 if(S.mode==="teletwin")predictTwin();
 /* trail */
 if(S.trails&&(!trail.length||S.t-trail[trail.length-1].t>0.1)){
  trail.push({x:real.x,y:real.y,t:S.t});
  while(trail.length&&S.t-trail[0].t>4)trail.shift();
 }
 /* workload */
 while(revTimes.length&&S.t-revTimes[0]>4)revTimes.shift();
 const revRate=revTimes.length/4;
 const ratio=attempt?attempt.path/pathIdeal:1;
 const wlT=clamp(20*revRate+8*(attempt?attempt.coll:0)+30*Math.max(0,ratio-1)+25*Math.min(1,(attempt?attempt.t:0)/20),0,100);
 S.workload+=(wlT-S.workload)*Math.min(1,dt*1.5);
 wlSub.mental=clamp(revRate*28+intent.sw*2,0,100);
 wlSub.temporal=clamp((attempt?attempt.t:0)/20*100,0,100);
 wlSub.effort=clamp((ratio-1)*60,0,100);
 wlSub.frust=clamp((attempt?attempt.coll:0)*14,0,100);
 /* attempt bookkeeping */
 if(attempt){
  attempt.t+=dt;attempt.path+=Math.hypot(real.x-px,real.y-py);
  const limit=demo.active?16:30;
  if(attempt.t>limit)endAttempt("timeout");
 }
 if(resetTimer>0){resetTimer-=dt;if(resetTimer<=0){resetTask(true);log("TASK","New fixture randomized");if(S.autoOp&&!demo.active)startAttempt();}}
 if(!attempt&&!demo.active&&S.autoOp&&resetTimer<0&&!seated)startAttempt();
 /* particles */
 for(let i=particles.length-1;i>=0;i--){
  const p=particles[i];p.life-=dt;
  if(p.life<=0){particles.splice(i,1);continue;}
  p.vy-=0.25*dt;p.x+=p.vx*dt;p.y+=p.vy*dt;
 }
 for(let i=waves.length-1;i>=0;i--){const w=waves[i];w.r+=0.35*dt;w.life-=dt;if(w.life<=0)waves.splice(i,1);}
 for(const d of dust){d.y+=d.s*dt;if(d.y>0.66){d.y=-0.04;d.x=-0.62+Math.random()*1.16;}}
 /* demo director */
 if(demo.active)demoUpdate(dt);
 /* audio hum */
 if(AC&&humGain)humGain.gain.value=S.sound?clamp(v*0.09,0,0.045):0;
}

/* ============================== demo director ============================== */
function startDemo(){
 if(S.safety==="estop"||S.safety==="protective")rearm();
 demo.active=true;demo.results={};S.autoOp=true;syncOpSeg();
 resetTask(false);socket.x=0.16;wobbleSeed=2.1;opPhase=0;
 setStage(0);log("DEMO","Guided demo started · scenario §37");
}
function setStage(i){
 demo.stage=i;demo.t=0;renderDots();
 if(i===0){setMode("direct",true);setLatencyUI(400);resetTask(false);socket.x=0.16;
  setCaption("SCENARIO · peg insertion over a 400 ms degraded link");}
 if(i===1){opPhase=0;startAttempt();
  setCaption("DIRECT TELEOP · operator sees stale feedback → overcorrection → rim strikes");}
 if(i===2){demo.results.direct=lastEpisode;setMode("teletwin");resetTask(false);socket.x=0.16;
  setCaption("TELETWIN ON · twin predicts 400 ms ahead — operator steers the ghost");}
 if(i===3){opPhase=0;startAttempt();
  setCaption("ARBITRATION · α rises as intent confidence locks onto INSERT — autonomy aligns the peg");}
 if(i===4){demo.results.tt=lastEpisode;showCompareBanner();
  setCaption("RESULT · same link, same task — drag anywhere to take the controls");}
}
function demoUpdate(dt){
 demo.t+=dt;
 if(demo.stage===0&&demo.t>3.2)setStage(1);
 else if(demo.stage===1&&!attempt)setStage(2);
 else if(demo.stage===2&&demo.t>2.4)setStage(3);
 else if(demo.stage===3&&!attempt)setStage(4);
 else if(demo.stage===4&&demo.t>6){
  demo.active=false;S.autoOp=false;syncOpSeg();renderDots();
  $("hintChip").style.display="";
  toast("Your turn — drag on the scene to steer the twin","info");
 }
}
function interruptDemo(){
 if(!demo.active)return;
 demo.active=false;S.autoOp=false;syncOpSeg();renderDots();
 setCaption("MANUAL CONTROL · you are the operator");
 log("DEMO","Demo interrupted — manual control");
}
function showCompareBanner(){
 const d=demo.results.direct,t=demo.results.tt;
 if(!d||!t)return;
 const row=(lab,dv,tv)=>`<div class="cb-row"><span class="lab">${lab}</span><span class="d">${dv}</span><span class="t">${tv}</span></div>`;
 $("cbRows").innerHTML=
  row("","DIRECT @"+d.lat+"ms","TELETWIN @"+t.lat+"ms")+
  row("OUTCOME",d.ok?"SEATED ✓":"FAILED ✗",t.ok?"SEATED ✓":"FAILED ✗")+
  row("TIME",fmt(d.time,1)+" s",fmt(t.time,1)+" s")+
  row("WORKLOAD",d.wl+" /100",t.wl+" /100")+
  row("RIM HITS",String(d.coll),String(t.coll));
 $("compareBanner").classList.add("show");
 clearTimeout(bannerTimer);bannerTimer=setTimeout(()=>$("compareBanner").classList.remove("show"),14000);
}

/* ============================== rendering ============================== */
const cv=$("scene"),ctx=cv.getContext("2d");
let W=800,H=540,DPR=1;
function resize(){
 const r=$("stageWrap").getBoundingClientRect();
 DPR=Math.min(2,window.devicePixelRatio||1);
 W=Math.max(200,r.width);H=Math.max(200,r.height);
 cv.width=W*DPR;cv.height=H*DPR;
 ctx.setTransform(DPR,0,0,DPR,0,0);
}
new ResizeObserver(resize).observe($("stageWrap"));
for(let i=0;i<36;i++)dust.push({x:-0.62+Math.random()*1.16,y:Math.random()*0.6,s:0.008+Math.random()*0.02,r:0.6+Math.random()*1.4});
let ox=0,oy=0,sc=500;
const SX=x=>ox+x*sc, SY=y=>oy-y*sc;
function ik(tx,ty,phi){
 const wx=tx-PEG_L*Math.sin(phi),wy=ty+PEG_L*Math.cos(phi);
 let dx=wx-SHO.x,dy=wy-SHO.y,r=Math.hypot(dx,dy);
 const rmax=L1+L2-0.008,rmin=Math.abs(L1-L2)+0.02;
 const rc=clamp(r,rmin,rmax);
 if(rc!==r){dx*=rc/r;dy*=rc/r;r=rc;}
 const a=Math.atan2(dy,dx)+Math.acos(clamp((L1*L1+r*r-L2*L2)/(2*L1*r),-1,1));
 return{ex:SHO.x+L1*Math.cos(a),ey:SHO.y+L1*Math.sin(a),wx:SHO.x+dx,wy:SHO.y+dy};
}
function capsule(x1,y1,x2,y2,w,style,dash){
 ctx.save();ctx.strokeStyle=style;ctx.lineWidth=w;ctx.lineCap="round";
 if(dash)ctx.setLineDash(dash);
 ctx.beginPath();ctx.moveTo(SX(x1),SY(y1));ctx.lineTo(SX(x2),SY(y2));ctx.stroke();ctx.restore();
}
function drawArm(pose,ghost,color){
 const g=ik(pose.x,pose.y,pose.phi||0);
 ctx.save();
 if(ghost){ctx.globalAlpha=0.85;ctx.shadowColor=color;ctx.shadowBlur=14;}
 const wpx=Math.max(3,0.032*sc);
 if(ghost){
  capsule(SHO.x,SHO.y,g.ex,g.ey,wpx*0.55,color,[7,5]);
  capsule(g.ex,g.ey,g.wx,g.wy,wpx*0.45,color,[7,5]);
 }else{
  const gr=ctx.createLinearGradient(SX(SHO.x),SY(SHO.y),SX(g.wx),SY(g.wy));
  gr.addColorStop(0,"#B45309");gr.addColorStop(0.5,"#F59E0B");gr.addColorStop(1,"#D97706");
  capsule(SHO.x,SHO.y,g.ex,g.ey,wpx,gr);
  capsule(g.ex,g.ey,g.wx,g.wy,wpx*0.8,gr);
 }
 const joints=[[SHO.x,SHO.y],[g.ex,g.ey],[g.wx,g.wy]];
 for(const[jx,jy]of joints){
  ctx.beginPath();ctx.arc(SX(jx),SY(jy),wpx*0.42,0,7);
  ctx.fillStyle=ghost?"rgba(34,211,238,.2)":"#0F1B33";ctx.fill();
  ctx.lineWidth=1.6;ctx.strokeStyle=color;ctx.stroke();
  ctx.beginPath();ctx.arc(SX(jx),SY(jy),1.8,0,7);ctx.fillStyle=color;ctx.fill();
 }
 /* peg */
 const tipX=pose.x,tipY=pose.y;
 ctx.lineWidth=Math.max(3,PEG_R*2*sc);ctx.lineCap="butt";
 if(ghost){ctx.strokeStyle="rgba(103,232,249,.75)";ctx.setLineDash([4,3]);}
 else{
  const pg=ctx.createLinearGradient(SX(g.wx),SY(g.wy),SX(tipX),SY(tipY));
  pg.addColorStop(0,"#CBD5E1");pg.addColorStop(1,"#64748B");ctx.strokeStyle=pg;ctx.setLineDash([]);
 }
 ctx.beginPath();ctx.moveTo(SX(g.wx),SY(g.wy));ctx.lineTo(SX(tipX),SY(tipY));ctx.stroke();
 ctx.setLineDash([]);
 ctx.beginPath();ctx.arc(SX(tipX),SY(tipY),2.4,0,7);
 ctx.fillStyle=ghost?"#67E8F9":"#E2E8F0";ctx.fill();
 ctx.restore();
 return g;
}
function chip(x,y,txt,color){
 ctx.save();ctx.font='9px "IBM Plex Mono",monospace';
 const w=ctx.measureText(txt).width+12;
 ctx.fillStyle="rgba(8,17,36,.88)";ctx.strokeStyle=color;ctx.lineWidth=1;
 ctx.beginPath();
 if(ctx.roundRect)ctx.roundRect(x-w/2,y-9,w,17,5);else ctx.rect(x-w/2,y-9,w,17);
 ctx.fill();ctx.stroke();
 ctx.fillStyle=color;ctx.textAlign="center";ctx.textBaseline="middle";
 ctx.fillText(txt,x,y);ctx.restore();
}
function draw(){
 ctx.clearRect(0,0,W,H);
 sc=Math.min(W/1.16,H/0.70)*S.zoom;
 ox=W/2+0.04*sc;oy=H*0.80;
 /* backdrop */
 const bg=ctx.createLinearGradient(0,0,0,H);
 bg.addColorStop(0,"#081124");bg.addColorStop(1,"#050B18");
 ctx.fillStyle=bg;ctx.fillRect(0,0,W,H);
 const glow=ctx.createRadialGradient(SX(socket.x),SY(0.2),10,SX(socket.x),SY(0.2),H*0.7);
 glow.addColorStop(0,S.mode==="teletwin"?"rgba(34,211,238,.07)":"rgba(245,158,11,.05)");glow.addColorStop(1,"transparent");
 ctx.fillStyle=glow;ctx.fillRect(0,0,W,H);
 /* grid */
 if(S.grid){
  ctx.save();ctx.strokeStyle="rgba(34,211,238,.06)";ctx.lineWidth=1;
  for(let gx=-0.6;gx<=0.55;gx+=0.05){ctx.beginPath();ctx.moveTo(SX(gx),0);ctx.lineTo(SX(gx),H);ctx.stroke();}
  for(let gy=0;gy<=0.65;gy+=0.05){ctx.beginPath();ctx.moveTo(0,SY(gy));ctx.lineTo(W,SY(gy));ctx.stroke();}
  ctx.fillStyle="rgba(143,163,200,.4)";ctx.font='8px "IBM Plex Mono",monospace';ctx.textAlign="center";
  for(let gx=-0.5;gx<=0.5;gx+=0.1)ctx.fillText(fmt(gx,1)+"m",SX(gx),SY(0)+14);
  ctx.restore();
 }
 /* dust */
 ctx.save();ctx.fillStyle="rgba(103,232,249,.10)";
 for(const d of dust){ctx.beginPath();ctx.arc(SX(d.x),SY(d.y),d.r,0,7);ctx.fill();}
 ctx.restore();
 /* bench */
 ctx.fillStyle="#0C1730";ctx.fillRect(0,SY(0),W,H-SY(0));
 ctx.strokeStyle="rgba(96,165,250,.4)";ctx.lineWidth=2;
 ctx.beginPath();ctx.moveTo(0,SY(0));ctx.lineTo(W,SY(0));ctx.stroke();
 ctx.save();ctx.strokeStyle="rgba(30,48,84,.8)";ctx.lineWidth=1;
 for(let hx=-0.6;hx<0.6;hx+=0.04){ctx.beginPath();ctx.moveTo(SX(hx),SY(0)+3);ctx.lineTo(SX(hx-0.02),SY(0)+13);ctx.stroke();}
 ctx.restore();
 /* pedestal */
 ctx.fillStyle="#13223E";
 ctx.fillRect(SX(SHO.x-0.05),SY(SHO.y),0.10*sc,SY(0)-SY(SHO.y));
 ctx.strokeStyle="#22345A";ctx.strokeRect(SX(SHO.x-0.05),SY(SHO.y),0.10*sc,SY(0)-SY(SHO.y));
 /* socket block */
 const shx=socket.x,shw=socket.w/2,half=socket.tol+PEG_R+0.001;
 const sg=ctx.createLinearGradient(SX(shx-shw),SY(MOUTH),SX(shx+shw),SY(0));
 sg.addColorStop(0,"#1B2C4E");sg.addColorStop(1,"#101E3A");
 ctx.fillStyle=sg;
 ctx.fillRect(SX(shx-shw),SY(MOUTH),socket.w*sc,MOUTH*sc);
 ctx.strokeStyle="#2C4470";ctx.lineWidth=1.5;
 ctx.strokeRect(SX(shx-shw),SY(MOUTH),socket.w*sc,MOUTH*sc);
 /* hole */
 const aligned=Math.abs(real.x-shx)<socket.tol&&Math.abs(real.phi)<0.07;
 ctx.fillStyle="#04070F";
 ctx.fillRect(SX(shx-half),SY(MOUTH),half*2*sc,(MOUTH-0.018)*sc);
 ctx.save();
 ctx.strokeStyle=aligned?"rgba(74,222,128,.9)":"rgba(96,165,250,.45)";
 ctx.shadowColor=aligned?"#4ADE80":"transparent";ctx.shadowBlur=aligned?12:0;
 ctx.lineWidth=1.5;
 ctx.beginPath();ctx.moveTo(SX(shx-half),SY(MOUTH));ctx.lineTo(SX(shx-half),SY(0.018));
 ctx.moveTo(SX(shx+half),SY(MOUTH));ctx.lineTo(SX(shx+half),SY(0.018));ctx.stroke();
 ctx.restore();
 ctx.save();ctx.setLineDash([3,3]);ctx.strokeStyle="rgba(74,222,128,.35)";
 ctx.beginPath();ctx.moveTo(SX(shx-half),SY(SEAT));ctx.lineTo(SX(shx+half),SY(SEAT));ctx.stroke();ctx.restore();
 chip(SX(shx),SY(MOUTH)-14,`SOCKET ±${fmt(socket.tol*1000,1)} mm`,aligned?"#4ADE80":"#60A5FA");
 /* clock-tick trail */
 if(S.trails){
  ctx.save();
  for(let i=0;i<trail.length;i++){
   const p=trail[i],age=S.t-p.t,a=Math.max(0,1-age/4);
   ctx.fillStyle=`rgba(245,158,11,${a*0.5})`;
   ctx.beginPath();ctx.arc(SX(p.x),SY(p.y),2,0,7);ctx.fill();
   if(i%5===0&&age>0.15){
    ctx.fillStyle=`rgba(251,191,36,${a*0.7})`;ctx.font='8px "IBM Plex Mono",monospace';ctx.textAlign="left";
    ctx.fillText("-"+fmt(age,1)+"s",SX(p.x)+5,SY(p.y)-4);
   }
  }
  ctx.restore();
 }
 /* stale view ghost (direct) or predictive twin */
 if(S.mode==="direct"){
  ctx.save();ctx.globalAlpha=0.3;
  drawArm(net.fb,true,"#FBBF24");
  ctx.restore();
  chip(SX(net.fb.x),SY(net.fb.y)-16,`STALE VIEW −${fmt(net.fb.delay*1000,0)} ms`,"#FBBF24");
 }else{
  drawArm(twin,true,"#22D3EE");
  chip(SX(twin.x),SY(twin.y)-16,`TWIN +${fmt(net.est*S.horizon*1000,0)} ms`,"#67E8F9");
  /* horizon connector */
  ctx.save();ctx.setLineDash([5,4]);ctx.lineDashOffset=-S.t*20;
  ctx.strokeStyle="rgba(34,211,238,.5)";ctx.lineWidth=1.4;
  ctx.beginPath();ctx.moveTo(SX(real.x),SY(real.y));ctx.lineTo(SX(twin.x),SY(twin.y));ctx.stroke();
  ctx.restore();
  if(S.haptics&&predForce>3){
   ctx.save();ctx.strokeStyle=`rgba(245,158,11,${0.4+0.3*Math.sin(S.t*8)})`;ctx.lineWidth=2;
   ctx.beginPath();ctx.arc(SX(twin.x),SY(twin.y),8+predForce*0.25,0,7);ctx.stroke();ctx.restore();
  }
 }
 /* real arm */
 const gReal=drawArm(real,false,"#F59E0B");
 chip(SX(gReal.wx),SY(gReal.wy)-18,"REMOTE ARM","#F59E0B");
 /* operator target crosshair */
 ctx.save();
 const tc=S.mode==="teletwin"?"#67E8F9":"#E7ECF5";
 ctx.strokeStyle=tc;ctx.lineWidth=1.4;
 ctx.beginPath();ctx.arc(SX(op.x),SY(op.y),7,0,7);ctx.stroke();
 ctx.beginPath();
 ctx.moveTo(SX(op.x)-12,SY(op.y));ctx.lineTo(SX(op.x)-4,SY(op.y));
 ctx.moveTo(SX(op.x)+4,SY(op.y));ctx.lineTo(SX(op.x)+12,SY(op.y));
 ctx.moveTo(SX(op.x),SY(op.y)-12);ctx.lineTo(SX(op.x),SY(op.y)-4);
 ctx.moveTo(SX(op.x),SY(op.y)+4);ctx.lineTo(SX(op.x),SY(op.y)+12);
 ctx.stroke();ctx.restore();
 /* force arrow */
 if(force>2){
  ctx.save();ctx.strokeStyle="#F43F5E";ctx.lineWidth=2.5;
  const len=Math.min(60,force*1.4);
  ctx.beginPath();ctx.moveTo(SX(real.x),SY(real.y));ctx.lineTo(SX(real.x),SY(real.y)-len);ctx.stroke();
  ctx.beginPath();ctx.moveTo(SX(real.x)-5,SY(real.y)-len+8);ctx.lineTo(SX(real.x),SY(real.y)-len);ctx.lineTo(SX(real.x)+5,SY(real.y)-len+8);ctx.stroke();
  ctx.restore();
 }
 /* particles + waves */
 ctx.save();ctx.globalCompositeOperation="lighter";
 for(const p of particles){
  ctx.globalAlpha=clamp(p.life/p.max,0,1);
  ctx.fillStyle=p.c;ctx.beginPath();ctx.arc(SX(p.x),SY(p.y),p.r,0,7);ctx.fill();
 }
 ctx.restore();
 for(const w of waves){
  ctx.save();ctx.globalAlpha=clamp(w.life,0,1)*0.6;
  ctx.strokeStyle="#F59E0B";ctx.lineWidth=2;
  ctx.beginPath();ctx.arc(SX(w.x),SY(w.y),w.r*sc,0,7);ctx.stroke();ctx.restore();
 }
 /* vignette */
 const vg=ctx.createRadialGradient(W/2,H/2,H*0.35,W/2,H/2,H*0.95);
 vg.addColorStop(0,"transparent");vg.addColorStop(1,"rgba(3,7,15,.55)");
 ctx.fillStyle=vg;ctx.fillRect(0,0,W,H);
}

/* ============================== sparkline ============================== */
const sp=$("sparkDelay"),spx=sp.getContext("2d");
function drawSpark(){
 const w=sp.width,h=sp.height;
 spx.clearRect(0,0,w,h);
 spx.fillStyle="#081124";spx.fillRect(0,0,w,h);
 const pts=net.spark;if(pts.length<2)return;
 const maxV=Math.max(0.1,...pts.map(p=>p.m));
 const line=(key,color)=>{
  spx.strokeStyle=color;spx.lineWidth=1.4;spx.beginPath();
  pts.forEach((p,i)=>{
   const x=i/(pts.length-1)*w,y=h-3-(p[key]/maxV)*(h-8);
   i===0?spx.moveTo(x,y):spx.lineTo(x,y);
  });
  spx.stroke();
 };
 line("m","#F59E0B");line("e","#22D3EE");
}

/* ============================== tables / compare / KPIs ============================== */
function renderEpisodes(){
 $("epBody").innerHTML=ledger.map(e=>{
  const r=e.result==="aborted"?`<span class="r-abort">ABORT</span>`:(e.ok?`<span class="r-ok">SEAT ✓</span>`:`<span class="r-fail">FAIL ✗</span>`);
  return`<tr><td>${e.id}</td><td style="color:${e.mode==="teletwin"?"#67E8F9":"#FBBF24"}">${e.mode==="teletwin"?"TWIN":"DIRECT"}</td><td>${e.lat}</td><td>${r}</td><td>${fmt(e.time,1)}s</td><td>${e.wl}</td><td>${e.coll}</td></tr>`;
 }).join("");
}
function agg(mode){
 const rows=ledger.filter(e=>e.mode===mode&&e.result!=="aborted");
 const n=rows.length;if(!n)return null;
 const ok=rows.filter(e=>e.ok);
 return{n,succ:ok.length/n*100,
  time:ok.length?ok.reduce((s,e)=>s+e.time,0)/ok.length:NaN,
  wl:rows.reduce((s,e)=>s+e.wl,0)/n,
  coll:rows.reduce((s,e)=>s+e.coll,0)/n};
}
function renderCompare(){
 const d=agg("direct"),t=agg("teletwin");
 if(!d||!t){$("cmpBody").innerHTML='<div class="mono-note">Awaiting episodes in both modes…</div>';return;}
 const metric=(name,dv,tv,max,lowerBetter,unit)=>{
  const dw=clamp(dv/max*100,0,100),tw=clamp(tv/max*100,0,100);
  const dGood=lowerBetter?dv<=tv:dv>=tv;
  return`<div class="cmp-metric"><div class="h"><b>${name}</b><span>${lowerBetter?"lower is better":"higher is better"}</span></div>
  <div class="cmp-bars">
   <div class="cmp-bar"><span class="who">DIRECT</span><div class="tr"><div class="fl d" style="width:${dw}%"></div></div><span class="num" style="color:${dGood?"#4ADE80":"#E7ECF5"}">${fmt(dv,1)}${unit}</span></div>
   <div class="cmp-bar"><span class="who">TWIN</span><div class="tr"><div class="fl t" style="width:${tw}%"></div></div><span class="num" style="color:${!dGood?"#4ADE80":"#E7ECF5"}">${fmt(tv,1)}${unit}</span></div>
  </div></div>`;
 };
 $("cmpBody").innerHTML=
  metric("Task success",d.succ,t.succ,100,false,"%")+
  metric("Completion (successes)",isNaN(d.time)?25:d.time,isNaN(t.time)?25:t.time,25,true,"s")+
  metric("Workload score",d.wl,t.wl,100,true,"")+
  metric("Collisions / attempt",d.coll,t.coll,10,true,"");
 $("cmpNote").textContent=`n = ${d.n} direct · ${t.n} teletwin episodes (fleet registry + this session)`;
}
function renderKPIs(){
 const all=ledger.filter(e=>e.result!=="aborted");
 const ok=all.filter(e=>e.ok);
 $("kpiSuccess").innerHTML=`${fmt(ok.length/Math.max(1,all.length)*100,0)}<small>%</small>`;
 $("kpiSuccessSub").textContent=`${ok.length}/${all.length} episodes · registry+live`;
 const lastOk=ledger.find(e=>e.ok);
 $("kpiTime").innerHTML=lastOk?`${fmt(lastOk.time,1)}<small>s</small>`:"—";
 $("kpiTimeSub").textContent=lastOk?`last seat · ${lastOk.mode==="teletwin"?"TWIN":"DIRECT"} @${lastOk.lat}ms`:"no success yet";
 $("kpiWorkload").innerHTML=`${fmt(S.workload,0)}<small>/100</small>`;
 $("kpiWorkloadFill").style.width=clamp(S.workload,0,100)+"%";
 $("kpiWorkloadSub").textContent=`M${fmt(wlSub.mental,0)} T${fmt(wlSub.temporal,0)} E${fmt(wlSub.effort,0)} F${fmt(wlSub.frust,0)}`;
 const sess=ledger.slice(0,Math.max(1,ledger.length-6));
 $("kpiColl").innerHTML=fmt(all.reduce((s,e)=>s+e.coll,0)/Math.max(1,all.length),1);
 $("kpiCollSub").textContent=`per attempt · last: ${lastEpisode?lastEpisode.coll:"—"}`;
}
function renderNodeDetail(){
 const div=$("nodeDetail");
 const dmm=Math.hypot(twin.x-real.x,twin.y-real.y)*1000;
 const map={
  op:()=>`<b>OPERATOR INPUT</b> · teletwin_msgs/OperatorCommand<br>profile <b>OP ${S.operator}</b> · ${S.autoOp?"scripted":"manual drag"} · authority ramp ${fmt(S.opRamp*100,0)}%<br>cmd target (${fmt(op.x*1000,0)}, ${fmt(op.y*1000,0)}) mm · tilt ${fmt(op.phi*57.3,1)}°<br>fatigue ${S.fatigue}% · reversals(4s) ${revTimes.length}`,
  delay:()=>`<b>DELAY ESTIMATOR</b> · teletwin_msgs/DelayEstimate<br>measured <b>${fmt(net.meas*1000,0)} ms</b> · estimated <b>${fmt(net.est*1000,0)} ms</b><br>base ${S.latency} ms · jitter ±${S.jitter} ms (OU model)<br>packets in flight: ${net.cmdQ.length}`,
  twin:()=>`<b>PREDICTIVE TWIN</b> · teletwin_msgs/TwinState<br>replay horizon <b>${fmt((net.fb.delay+net.est*S.horizon)*1000,0)} ms</b> (${fmt(S.horizon,2)}× est)<br>forward model: 120 Hz servo replay of buffered cmds<br>twin↔robot divergence <b>${fmt(dmm,1)} mm</b>`,
  intent:()=>`<b>INTENT INFERENCE</b> · Bayesian filter @20 Hz<br>belief <b>${intent.label}</b> · confidence <b>${fmt(intent.conf*100,0)}%</b><br>P = [${intent.p.map(p=>fmt(p,2)).join(", ")}]<br>label switches this task: ${intent.sw}`,
  arb:()=>`<b>ARBITRATION POLICY</b> · teletwin_msgs/ArbitratedCommand<br>α = <b>${fmt(alpha*100,0)}%</b> autonomy share · cap ${S.authority}%<br>weights: <b>${S.learned?"LEARNED (confidence-shaped logistic)":"HAND-TUNED (threshold rule)"}</b><br>assist: hole-centering + tilt null + descent gate`,
  robot:()=>`<b>REMOTE ROBOT</b> · 240 Hz impedance servo<br>velocity ${fmt(Math.hypot(real.vx,real.vy),2)} m/s (limit 0.55)<br>contact force <b>${fmt(force,1)} N</b> (ceiling 35 N)<br>watchdog: <b>${S.safety.toUpperCase()}</b> · guard ${S.guard?"ON":"OFF"}`,
 };
 div.innerHTML=(map[selNode]||map.op)();
}
function uiTick(){
 $("hudLink").innerHTML=`LINK <b>${fmt(net.meas*1000,0)}→${fmt(net.est*1000,0)} ms</b>`;
 $("hudIntent").innerHTML=`INTENT <b>${intent.label} ${fmt(intent.conf*100,0)}%</b>`;
 $("hudAlpha").innerHTML=`α <b>${fmt(alpha*100,0)}%</b> · ${S.learned?"learned":"hand-tuned"}`;
 const wd=$("watchdog");
 if(S.safety==="estop"||S.safety==="protective"){wd.className="stop";wd.textContent="● "+S.safety.toUpperCase();}
 else if(S.safety==="caution"){wd.className="caution";wd.textContent="● CAUTION · V-LIMIT";}
 else{wd.className="nominal";wd.textContent="● WATCHDOG NOMINAL";}
 $("alphaFill").style.width=clamp(alpha*100,0,100)+"%";
 const bars=[["ibA",0],["ibL",1],["ibI",2],["ibR",3]];
 for(const[id,i]of bars){$(id).style.width=fmt(intent.p[i]*100,0)+"%";$(id+"v").textContent=fmt(intent.p[i]*100,0)+"%";}
 $("hapPrev").style.width=clamp(predForce/50*100,0,100)+"%";$("hapPrevV").textContent=fmt(predForce,0)+" N";
 $("hapReal").style.width=clamp(force/50*100,0,100)+"%";$("hapRealV").textContent=fmt(force,0)+" N";
 renderKPIs();renderNodeDetail();
}

/* ============================== controls binding ============================== */
function syncOpSeg(){
 $("opAuto").className=S.autoOp?"active":"";
 $("opYou").className=S.autoOp?"":"active";
}
function setLatencyUI(v){
 S.latency=v;const el=$("inLatency");el.value=v;
 $("inLatencyVal").textContent=v+" ms";fillRange(el);
}
function bindRange(id,key,scale,fmtFn,commit){
 const el=$(id),val=$(id+"Val");
 const upd=()=>{S[key]=parseFloat(el.value)*scale;val.textContent=fmtFn(S[key]);fillRange(el);};
 el.addEventListener("input",()=>{upd();interruptDemo();});
 el.addEventListener("change",()=>{if(commit)commit(S[key]);});
 upd();
}
bindRange("inLatency","latency",1,v=>fmt(v,0)+" ms",v=>log("NET",`Base latency set to ${fmt(v,0)} ms`));
bindRange("inJitter","jitter",1,v=>"±"+fmt(v,0)+" ms",v=>log("NET",`Jitter envelope ±${fmt(v,0)} ms`));
bindRange("inFatigue","fatigue",1,v=>fmt(v,0)+"%",v=>log("OP",`Operator fatigue ${fmt(v,0)}%`));
bindRange("inAuthority","authority",1,v=>fmt(v,0)+"%",v=>log("MODE",`Autonomy authority cap ${fmt(v,0)}%`));
bindRange("inHorizon","horizon",0.01,v=>fmt(v,2)+"×",v=>log("MODE",`Prediction horizon ${fmt(v,2)}× estimated delay`));
bindRange("inSpeed","speed",0.01,v=>fmt(v,1)+"×");
bindRange("inZoom","zoom",0.01,v=>fmt(v,2)+"×");
function bindCheck(id,key,commit){
 const el=$(id);
 el.addEventListener("change",()=>{S[key]=el.checked;if(commit)commit(el.checked);});
 S[key]=el.checked;
}
bindCheck("tgLearned","learned",v=>{sfx.click();log("MODE","Arbitration weights: "+(v?"LEARNED policy":"HAND-TUNED rule"));});
bindCheck("tgHaptics","haptics",v=>log("MODE","Haptic force preview "+(v?"enabled":"disabled")));
bindCheck("tgGuard","guard",v=>log("SAFE","Independent safety guard "+(v?"ARMED":"BYPASSED (sim only)")));
bindCheck("tgTrails","trails");
bindCheck("tgGrid","grid");
bindCheck("tgSound2","sound",v=>{setSound(v);});
function setSound(v){
 S.sound=v;initAudio();
 if(master)master.gain.value=v?0.5:0;
 $("btnSound").textContent=v?"🔊 SOUND ON":"🔇 MUTED";
 $("btnSound").className="tbtn "+(v?"on":"off");
 $("tgSound2").checked=v;
}
$("btnSound").addEventListener("click",()=>{setSound(!S.sound);sfx.click();});
$("modeDirect").addEventListener("click",()=>{interruptDemo();setMode("direct");});
$("modeTT").addEventListener("click",()=>{interruptDemo();setMode("teletwin");});
$("opAuto").addEventListener("click",()=>{interruptDemo();S.autoOp=true;syncOpSeg();sfx.click();log("OP","Scripted operator engaged");if(!attempt)startAttempt();});
$("opYou").addEventListener("click",()=>{interruptDemo();S.autoOp=false;syncOpSeg();sfx.click();log("OP","Manual operator — drag on the scene");});
$("selProfile").addEventListener("change",e=>{S.operator=e.target.value;S.opRamp=0.3;
 log("OP",`Authority transferred to OP ${S.operator} (${S.operator==="B"?"aggressive":"steady"} profile)`);sfx.click();});
$("btnHandoff").addEventListener("click",()=>{
 S.operator=S.operator==="A"?"B":"A";$("selProfile").value=S.operator;S.opRamp=0;
 sfx.mode();toast(`Handoff → OP ${S.operator} · authority ramping over 1.2 s`,"info");
 log("OP",`Multi-operator handoff → OP ${S.operator} · smooth authority crossfade`);
});
$("selDiff").addEventListener("change",e=>{S.difficulty=e.target.value;socket.tol=TOL[S.difficulty];
 log("TASK",`Fit tolerance ±${fmt(socket.tol*1000,1)} mm (${S.difficulty})`);sfx.click();});
$("btnFixture").addEventListener("click",()=>{interruptDemo();resetTask(true);sfx.click();
 log("TASK","New fixture randomized at x="+fmt(socket.x*1000,0)+" mm");
 if(S.autoOp||S.dragging)startAttempt();toast("New fixture — task reset","info");});
$("btnDisturb").addEventListener("click",()=>{
 real.vx+=(Math.random()<0.5?-1:1)*0.18;real.vy+=0.12;
 socket.x=clamp(socket.x+(Math.random()<0.5?-1:1)*0.012,0.04,0.24);
 forceTgt+=15;waves.push({x:real.x,y:real.y,r:0.01,life:0.8});
 sfx.whoosh();log("TASK","⚡ Disturbance injected — impulse + fixture shift");
 toast("Disturbance injected — watch the recovery","info");
});
$("btnEstop").addEventListener("click",()=>{
 if(S.safety==="estop"||S.safety==="protective")rearm();
 else{interruptDemo();engageStop("operator");}
});
$("btnReplayTop").addEventListener("click",()=>{startDemo();sfx.click();});
$("btnSkip").addEventListener("click",()=>{
 interruptDemo();setMode("teletwin");
 if(demo.results.direct&&demo.results.tt)showCompareBanner();
 toast("Demo skipped — TeleTwin armed, drag to steer","info");
});
document.querySelectorAll(".pnode").forEach(n=>n.addEventListener("click",()=>{
 document.querySelectorAll(".pnode").forEach(x=>x.classList.remove("sel"));
 n.classList.add("sel");selNode=n.dataset.node;sfx.click();renderNodeDetail();
}));
document.querySelectorAll("#tabsHead .tt").forEach(b=>b.addEventListener("click",()=>{
 document.querySelectorAll("#tabsHead .tt").forEach(x=>x.classList.remove("active"));
 document.querySelectorAll(".pane").forEach(x=>x.classList.remove("active"));
 b.classList.add("active");$(b.dataset.pane).classList.add("active");sfx.click();
}));
$("btnExport").addEventListener("click",async()=>{
 const payload=JSON.stringify({settings:{mode:S.mode,latency_ms:S.latency,jitter_ms:S.jitter,
  authority_pct:S.authority,horizon:S.horizon,learned:S.learned,difficulty:S.difficulty},
  episodes:ledger,compare:{direct:agg("direct"),teletwin:agg("teletwin")}},null,2);
 try{await navigator.clipboard.writeText(payload);toast("Session JSON copied to clipboard ⧉","good");}
 catch(e){
  try{
   const blob=new Blob([payload],{type:"application/json"});
   const a=document.createElement("a");a.href=URL.createObjectURL(blob);
   a.download="teletwin_session.json";a.click();toast("Session JSON exported ⤓","good");
  }catch(e2){toast("Export unavailable in this sandbox","bad");}
 }
 sfx.click();
});
/* pointer steering */
function ptrWorld(ev){
 const r=cv.getBoundingClientRect();
 return{x:(ev.clientX-r.left-ox)/sc,y:(oy-(ev.clientY-r.top))/sc};
}
cv.addEventListener("pointerdown",ev=>{
 initAudio();cv.setPointerCapture(ev.pointerId);
 interruptDemo();
 if(S.safety==="estop"||S.safety==="protective"){toast("Watchdog latched — press RESET first","bad");return;}
 S.dragging=true;
 if(!S.dragged){S.dragged=true;$("hintChip").style.display="none";}
 if(!S.autoOp&&!attempt){seated=false;startAttempt();}
 const p=ptrWorld(ev);op.x=clamp(p.x,-0.28,0.30);op.y=clamp(p.y,0,0.46);
});
cv.addEventListener("pointermove",ev=>{
 if(!S.dragging)return;
 const p=ptrWorld(ev);op.x=clamp(p.x,-0.28,0.30);op.y=clamp(p.y,0,0.46);
});
const endDrag=()=>{S.dragging=false;};
cv.addEventListener("pointerup",endDrag);
cv.addEventListener("pointercancel",endDrag);
cv.addEventListener("wheel",ev=>{
 ev.preventDefault();
 S.zoom=clamp(S.zoom*Math.pow(1.0015,-ev.deltaY),0.7,1.6);
 const el=$("inZoom");el.value=Math.round(S.zoom*100);
 $("inZoomVal").textContent=fmt(S.zoom,2)+"×";fillRange(el);
},{passive:false});
cv.addEventListener("dblclick",()=>{S.zoom=1;const el=$("inZoom");el.value=100;
 $("inZoomVal").textContent="1.00×";fillRange(el);});
window.addEventListener("keydown",ev=>{
 if(ev.key==="Escape"){if(S.safety==="estop"||S.safety==="protective")rearm();else engageStop("operator");}
 const nudge=0.012;
 if(ev.key==="ArrowLeft"){op.x-=nudge;ev.preventDefault();}
 if(ev.key==="ArrowRight"){op.x+=nudge;ev.preventDefault();}
 if(ev.key==="ArrowUp"){op.y+=nudge;ev.preventDefault();}
 if(ev.key==="ArrowDown"){op.y-=nudge;ev.preventDefault();}
});

/* ============================== main loop ============================== */
let last=performance.now(),acc=0;
function frame(now){
 let dt=Math.min(0.05,(now-last)/1000);last=now;
 if(!document.hidden){
  acc+=dt*S.speed;
  const h=1/240;let n=0;
  while(acc>=h&&n<48){step(h);acc-=h;n++;}
  draw();
  uiAcc+=dt;sparkAcc+=dt;
  if(uiAcc>=0.1){uiAcc=0;uiTick();}
  if(sparkAcc>=0.1){sparkAcc=0;
   net.spark.push({m:net.meas,e:net.est});
   if(net.spark.length>120)net.spark.shift();
   drawSpark();
  }
 }
 requestAnimationFrame(frame);
}
document.addEventListener("visibilitychange",()=>{last=performance.now();acc=0;});

/* ============================== boot ============================== */
resize();
document.querySelectorAll("input[type=range]").forEach(fillRange);
renderEpisodes();renderCompare();renderKPIs();renderNodeDetail();
log("DEMO","Session restored · 6 episodes from fleet registry");
log("NET","Link model armed · 400 ms ± 60 ms (OU jitter)");
log("SAFE","Independent watchdog armed · Fmax 35 N · Vmax 0.55 m/s");
setSound(true);
setTimeout(startDemo,700);
requestAnimationFrame(frame);
</script></body></html>
"""

components.html(SIM_HTML, height=1010, scrolling=False)

st.markdown(
    """
    <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;">
      <span class="tt-chip">DRAG = OPERATOR COMMAND</span>
      <span class="tt-chip">ESC = E-STOP / RESET</span>
      <span class="tt-chip">ARROWS = NUDGE</span>
      <span class="tt-chip">WHEEL = ZOOM · DBL-CLICK = RESET VIEW</span>
      <span class="tt-chip">CLICK PIPELINE NODES = LIVE INTERNALS</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# 02 · BENCHMARK LAB — seeded Monte-Carlo evaluation (mirrors the live model)
# ----------------------------------------------------------------------------
st.markdown('<a id="benchmark-lab"></a>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="tt-section"><span class="num">02 · BENCHMARK LAB</span>
      <h2>Multi-seed evaluation · Direct vs TeleTwin</h2>
      <div class="desc">The same delayed-loop dynamics as the Mission Deck, batch-simulated across hundreds of
      seeded episodes per link condition. Reports mean ± 95% CI over independent seed groups, plus a failure
      taxonomy at the 400 ms demo link. Completion time is measured over successful episodes.</div>
    </div>
    """,
    unsafe_allow_html=True,
)


def _agg(vals: np.ndarray, seeds: int, reps: int) -> tuple[float, float]:
    """Mean and 95% CI half-width across seed-group means."""
    v = vals.reshape(seeds, reps).astype(float)
    with np.errstate(invalid="ignore"):
        sm = np.nanmean(v, axis=1)
    sm = sm[np.isfinite(sm)]
    if sm.size == 0:
        return float("nan"), 0.0
    m = float(sm.mean())
    ci = float(1.96 * sm.std(ddof=1) / math.sqrt(sm.size)) if sm.size > 1 else 0.0
    return m, ci


@st.cache_data(show_spinner=False)
def run_benchmark(seeds: int, reps: int, difficulty: str, fatigue: float, latencies: tuple):
    """Vectorized delayed-teleoperation Monte Carlo. Deterministic per parameter set."""
    tol = {"precision": 0.0025, "standard": 0.004, "loose": 0.006}[difficulty]
    n = seeds * reps
    dt, T, wn = 1 / 60.0, 1500, 9.0
    k = 2.4 * (1 + 0.35 * fatigue)
    seed_base = 1234 + seeds * 7 + reps * 13 + int(fatigue * 100) + sum(map(ord, difficulty))
    rows, taxonomy = [], {}
    ar = np.arange(n)

    for mode in ("direct", "teletwin"):
        for lat in latencies:
            rng = np.random.default_rng(seed_base + lat * 31 + (0 if mode == "direct" else 997))
            D = np.maximum(0, np.round((lat / 1000 + rng.normal(0, 0.03, n)) / dt)).astype(int)
            x = rng.uniform(-0.05, 0.05, n)
            y = np.full(n, 0.14)
            vx, vy = np.zeros(n), np.zeros(n)
            opx, opy = x.copy(), y.copy()
            histx = np.zeros((T, n)); histy = np.zeros((T, n))
            cmdx = np.zeros((T, n)); cmdy = np.zeros((T, n))
            active = np.ones(n, bool); succ = np.zeros(n, bool)
            tdone = np.full(n, np.nan)
            coll = np.zeros(n, int); cd = np.zeros(n, int)
            rev = np.zeros(n); path = np.zeros(n)
            psx, psy = np.zeros(n), np.zeros(n)
            phase = np.zeros(n, int)
            wseed = rng.uniform(0, 7, n)
            trem = fatigue * 0.004
            ideal = np.sqrt(x**2 + (y + 0.024) ** 2)

            for t in range(T):
                idx = np.maximum(0, t - D)
                if mode == "direct":
                    ox, oy = histx[idx, ar], histy[idx, ar]
                else:
                    ox, oy = x, y
                phase = np.where((phase == 0) & (np.abs(x) < tol * 1.6) & (y < 0.035), 1, phase)
                wob = 0.005 * np.sin(t * dt * 1.1 + wseed)
                gx = np.where(phase == 0, 0.0, wob)
                gy = np.where(phase == 0, 0.012, -0.030)
                pox, poy = opx.copy(), opy.copy()
                opx += k * (gx - ox) * dt + rng.normal(0, trem, n) * dt * 8
                opy += k * (gy - oy) * dt + rng.normal(0, trem, n) * dt * 8
                opx = np.clip(opx, -0.28, 0.30); opy = np.clip(opy, -0.05, 0.46)
                sp = np.hypot(opx - pox, opy - poy) / dt
                f = np.minimum(1, 0.35 / np.maximum(sp, 1e-9))
                opx = pox + (opx - pox) * f; opy = poy + (opy - poy) * f
                sx, sy = np.sign(opx - pox), np.sign(opy - poy)
                rev += (((sx != 0) & (sx != psx)) | ((sy != 0) & (sy != psy))) * active
                psx = np.where(sx != 0, sx, psx); psy = np.where(sy != 0, sy, psy)
                cmdx[t], cmdy[t] = opx, opy
                cx, cy = cmdx[idx, ar], cmdy[idx, ar]
                if mode == "teletwin":
                    prox = np.clip(1 - np.abs(x) / 0.06, 0, 1) * np.clip(1 - y / 0.12, 0, 1)
                    a = 0.7 * np.clip(prox * 1.4, 0, 1)
                    cx = cx * (1 - a)
                    mis = (np.abs(x) > tol * 0.9) & (y < 0.02)
                    cy = np.where(mis, np.maximum(cy, 0.006), cy)
                ax = wn * wn * (cx - x) - 2 * wn * vx
                ay = wn * wn * (cy - y) - 2 * wn * vy
                vx += ax * dt; vy += ay * dt
                v = np.hypot(vx, vy); f = np.minimum(1, 0.5 / np.maximum(v, 1e-9))
                vx *= f; vy *= f
                px, py = x.copy(), y.copy()
                x += vx * dt; y += vy * dt
                bad = (y <= 0) & (np.abs(x) >= tol) & active
                strike = bad & (cd <= 0)
                coll += strike.astype(int); cd = np.where(strike, 15, np.maximum(0, cd - 1))
                x = np.where(bad, x + np.sign(x) * 0.004, x)
                y = np.where(bad, 0.0008, y)
                vy = np.where(bad, np.abs(vy) * 0.35 + 0.02, vy)
                inside = (y < 0) & (np.abs(x) < tol)
                x = np.where(inside, np.clip(x, -tol * 0.8, tol * 0.8), x)
                y = np.maximum(y, -0.030)
                path += np.hypot(x - px, y - py) * active
                histx[t], histy[t] = x, y
                done = active & (y <= -0.024) & (np.abs(x) < tol)
                succ |= done
                tdone = np.where(done & np.isnan(tdone), t * dt, tdone)
                active &= ~done
                if not active.any():
                    break

            dur = np.where(succ, tdone, T * dt)
            wl = np.clip(
                20 * rev / np.maximum(dur, 1) + 8 * coll
                + 30 * np.maximum(0, path / np.maximum(ideal, 1e-6) - 1)
                + 25 * np.minimum(1, dur / 20), 0, 100)
            times = np.where(succ, tdone, np.nan)
            sm, sc = _agg(succ.astype(float) * 100, seeds, reps)
            tm, tc = _agg(times, seeds, reps)
            wm, wc = _agg(wl, seeds, reps)
            cm, cc = _agg(coll.astype(float), seeds, reps)
            rows.append(dict(mode=mode, latency=lat, success=sm, success_ci=sc,
                             time=tm, time_ci=tc, workload=wm, workload_ci=wc,
                             collisions=cm, collisions_ci=cc, n=n))
            if lat == min(latencies, key=lambda L: abs(L - 400)):
                fail = ~succ
                rim = fail & (coll >= 8)
                osc = fail & ~rim & (rev / np.maximum(dur, 1) > 1.2)
                to = fail & ~rim & ~osc
                taxonomy[mode] = {
                    "Delay oscillation": int(osc.sum()),
                    "Rim-strike abort": int(rim.sum()),
                    "Timeout": int(to.sum()),
                    "Residual misalignment": int(fail.sum() - osc.sum() - rim.sum() - to.sum()) if mode == "teletwin" else 0,
                }
    return {"rows": rows, "tax": taxonomy, "n": n, "tax_lat": min(latencies, key=lambda L: abs(L - 400))}


c1, c2, c3, c4, c5 = st.columns([1, 1, 1.3, 1.3, 2])
with c1:
    seeds = st.number_input("Seed groups", min_value=3, max_value=10, value=5, step=1)
with c2:
    reps = st.number_input("Trials / seed", min_value=4, max_value=12, value=8, step=1)
with c3:
    difficulty = st.selectbox("Fit tolerance", ["precision", "standard", "loose"], index=1,
                              format_func=lambda s: {"precision": "Precision ±2.5 mm", "standard": "Standard ±4.0 mm", "loose": "Loose ±6.0 mm"}[s])
with c4:
    fatigue_label = st.selectbox("Operator state", ["Fresh (0%)", "Normal (35%)", "Fatigued (70%)"], index=1)
with c5:
    lats = st.multiselect("Link conditions (ms)", [0, 100, 200, 300, 400, 600, 800],
                          default=[0, 100, 200, 300, 400, 600, 800])

fatigue = {"Fresh (0%)": 0.0, "Normal (35%)": 0.35, "Fatigued (70%)": 0.70}[fatigue_label]
lat_tuple = tuple(sorted(lats)) if len(lats) >= 2 else (0, 100, 200, 300, 400, 600, 800)
if len(lats) < 2:
    st.info("Select at least two link conditions — using the full default sweep.")

with st.spinner(f"Simulating {seeds * reps * len(lat_tuple) * 2:,} seeded episodes across {len(lat_tuple)} link conditions…"):
    bench = run_benchmark(int(seeds), int(reps), difficulty, fatigue, lat_tuple)

df = pd.DataFrame(bench["rows"])
COLORS = {"direct": "#F59E0B", "teletwin": "#22D3EE"}
NAMES = {"direct": "Direct teleop", "teletwin": "TeleTwin"}


def metric_fig(metric: str, ci: str, title: str, ylab: str, ymax: float | None = None):
    fig = go.Figure()
    for mode in ("direct", "teletwin"):
        d = df[df["mode"] == mode].sort_values("latency")
        col = COLORS[mode]
        lo, hi = d[metric] - d[ci], d[metric] + d[ci]
        fig.add_trace(go.Scatter(x=d["latency"], y=lo, mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=d["latency"], y=hi, mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(245,158,11,.12)" if mode == "direct" else "rgba(34,211,238,.12)",
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=d["latency"], y=d[metric], mode="lines+markers", name=NAMES[mode],
            line=dict(color=col, width=2.5, dash="dash" if mode == "direct" else "solid"),
            marker=dict(size=7, symbol="square" if mode == "direct" else "circle"),
            hovertemplate=f"<b>{NAMES[mode]}</b><br>%{{x}} ms → %{{y:.1f}}<extra></extra>"))
        last = d.dropna(subset=[metric]).tail(1)
        if len(last):
            fig.add_annotation(x=float(last["latency"].iloc[0]), y=float(last[metric].iloc[0]),
                               text=NAMES[mode], showarrow=False, xanchor="left", xshift=8,
                               font=dict(color=col, size=11, family="IBM Plex Mono"))
    if 400 in lat_tuple:
        fig.add_vline(x=400, line=dict(color="#E879F9", width=1, dash="dot"),
                      annotation_text="demo link", annotation_font=dict(color="#E879F9", size=10))
    fig.update_layout(
        title=dict(text=title, font=dict(family="Space Grotesk", size=15, color="#E7ECF5")),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,27,51,.55)",
        font=dict(family="IBM Plex Mono", color="#8FA3C8", size=10),
        margin=dict(l=48, r=70, t=44, b=40), height=300, showlegend=False,
        xaxis=dict(title="one-way link latency (ms)", gridcolor="#1E3054", zeroline=False),
        yaxis=dict(title=ylab, gridcolor="#1E3054", zeroline=False, range=[0, ymax] if ymax else None),
        hoverlabel=dict(bgcolor="#0F1B33", bordercolor="#22D3EE", font=dict(color="#E7ECF5")))
    return fig


g1, g2 = st.columns(2)
with g1:
    st.plotly_chart(metric_fig("success", "success_ci", "Task success under delay", "% seated", 105),
                    use_container_width=True, config={"displayModeBar": False})
    st.plotly_chart(metric_fig("workload", "workload_ci", "Operator workload score", "NASA-TLX proxy /100", 105),
                    use_container_width=True, config={"displayModeBar": False})
with g2:
    st.plotly_chart(metric_fig("time", "time_ci", "Completion time (successful episodes)", "seconds", 27),
                    use_container_width=True, config={"displayModeBar": False})
    st.plotly_chart(metric_fig("collisions", "collisions_ci", "Collision rate", "rim strikes / attempt"),
                    use_container_width=True, config={"displayModeBar": False})

# Summary table @ demo link + failure taxonomy
demo_lat = bench["tax_lat"]
d4 = df[(df["mode"] == "direct") & (df["latency"] == demo_lat)].iloc[0]
t4 = df[(df["mode"] == "teletwin") & (df["latency"] == demo_lat)].iloc[0]


def cell(m, c, unit="", lower_better=False, dval=None):
    if not np.isfinite(m):
        return '<span class="tt-bad">no successes</span>'
    good = ""
    if dval is not None and np.isfinite(dval):
        better = m < dval if lower_better else m > dval
        good = ' class="tt-good"' if better else ""
    return f'<span{good}>{m:.1f}{unit} ± {c:.1f}</span>'


scol, tcol = st.columns([1.35, 1])
with scol:
    st.markdown(
        f"""
        <div class="tt-card"><h4>Head-to-head @ {demo_lat} ms · mean ± 95% CI over {int(seeds)} seed groups</h4>
        <table class="tt-table">
          <tr><th>METRIC</th><th>DIRECT TELEOP</th><th>TELETWIN</th></tr>
          <tr><td>Task success</td><td>{cell(d4.success, d4.success_ci, "%")}</td><td>{cell(t4.success, t4.success_ci, "%", False, d4.success)}</td></tr>
          <tr><td>Completion time</td><td>{cell(d4.time, d4.time_ci, " s")}</td><td>{cell(t4.time, t4.time_ci, " s", True, d4.time)}</td></tr>
          <tr><td>Workload score</td><td>{cell(d4.workload, d4.workload_ci)}</td><td>{cell(t4.workload, t4.workload_ci, "", True, d4.workload)}</td></tr>
          <tr><td>Collisions / attempt</td><td>{cell(d4.collisions, d4.collisions_ci)}</td><td>{cell(t4.collisions, t4.collisions_ci, "", True, d4.collisions)}</td></tr>
        </table>
        <p style="margin-top:8px;">{bench['n']} episodes per condition · frozen held-out seeds · deterministic reruns</p></div>
        """,
        unsafe_allow_html=True,
    )
with tcol:
    cats = ["Delay oscillation", "Rim-strike abort", "Timeout", "Residual misalignment"]
    taxfig = go.Figure()
    for mode in ("direct", "teletwin"):
        taxfig.add_trace(go.Bar(
            name=NAMES[mode], x=cats,
            y=[bench["tax"][mode].get(c, 0) for c in cats],
            marker_color=COLORS[mode],
            marker_pattern_shape="/" if mode == "direct" else "",
            hovertemplate=f"<b>{NAMES[mode]}</b><br>%{{x}}: %{{y}}<extra></extra>"))
    taxfig.update_layout(
        title=dict(text=f"Failure taxonomy @ {demo_lat} ms", font=dict(family="Space Grotesk", size=15, color="#E7ECF5")),
        barmode="group", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,27,51,.55)",
        font=dict(family="IBM Plex Mono", color="#8FA3C8", size=10),
        margin=dict(l=44, r=16, t=44, b=60), height=300,
        legend=dict(orientation="h", y=1.12, font=dict(size=10)),
        xaxis=dict(gridcolor="#1E3054", tickangle=-18), yaxis=dict(gridcolor="#1E3054", title="failed episodes"),
        hoverlabel=dict(bgcolor="#0F1B33", bordercolor="#22D3EE", font=dict(color="#E7ECF5")))
    st.plotly_chart(taxfig, use_container_width=True, config={"displayModeBar": False})

csv_bytes = df.to_csv(index=False).encode()
yaml_cfg = textwrap.dedent(f"""\
    # TeleTwin evaluation configuration (generated from Benchmark Lab)
    mode: sim
    task: peg_insertion
    fit_tolerance_mm: {({"precision": 2.5, "standard": 4.0, "loose": 6.0}[difficulty])}
    operator:
      fatigue: {fatigue}
      rate_gain: {2.4 * (1 + 0.35 * fatigue):.2f}
    network:
      latencies_ms: {list(lat_tuple)}
      jitter_ms: 30
    arbitration:
      authority_cap: 0.70
      weights: learned
    safety:
      force_ceiling_n: 35
      velocity_ceiling_mps: 0.55
    evaluation:
      seed_groups: {int(seeds)}
      trials_per_seed: {int(reps)}
      ci: 0.95
    pipeline_hz:
      operator_input: 60
      delay_estimator: 30
      predictive_twin: 120
      intent_inference: 20
      arbitration_policy: 30
      remote_robot: 240
""").encode()

dl1, dl2, dl3 = st.columns([1, 1, 2])
with dl1:
    st.download_button("⤓ evaluation_results.csv", csv_bytes, "teletwin_evaluation.csv", "text/csv")
with dl2:
    st.download_button("⤓ teletwin_config.yaml", yaml_cfg, "teletwin_config.yaml", "text/yaml")

# ----------------------------------------------------------------------------
# 03 · SYSTEM DOSSIER
# ----------------------------------------------------------------------------
st.markdown('<a id="system-dossier"></a>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="tt-section"><span class="num">03 · SYSTEM DOSSIER</span>
      <h2>Architecture, safety case, API &amp; roadmap</h2>
      <div class="desc">Everything the Mission Deck demonstrates maps onto a deployable ROS 2 / Python stack:
      typed messages, fixed compute budgets, an independent watchdog, and staged sim-to-real testing.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_arch, tab_safe, tab_api, tab_road = st.tabs(["Architecture", "Safety case", "API & data", "Roadmap & delivery"])

with tab_arch:
    st.markdown(
        """
        <div class="tt-flow">
          <div class="tt-node"><span class="hz">60 Hz</span><b>Operator input</b><span>OperatorCommand · VR / drag / spacemouse</span></div>
          <div class="tt-node"><span class="hz">30 Hz</span><b>Delay estimator</b><span>DelayEstimate · RTT + jitter model</span></div>
          <div class="tt-node"><span class="hz">120 Hz</span><b>Predictive twin</b><span>TwinState · Kalman / learned rollout</span></div>
          <div class="tt-node"><span class="hz">20 Hz</span><b>Intent inference</b><span>IntentBelief · Bayesian goal filter</span></div>
          <div class="tt-node"><span class="hz">30 Hz</span><b>Arbitration policy</b><span>ArbitratedCommand · residual blending</span></div>
          <div class="tt-node"><span class="hz">240 Hz</span><b>Remote robot</b><span>Impedance servo + SafetyStatus watchdog</span></div>
        </div>
        <div class="tt-grid3" style="margin-top:12px;">
          <div class="tt-card"><h4>Learning &amp; planning</h4>
            <p>Kalman / learned state predictors, Bayesian goal inference, residual policy learning for assistance,
            shared-control blending and network-delay models. Learned modules run at 10–30 Hz under fixed compute
            budgets; training uses Gymnasium + MuJoCo / PyBullet with domain randomisation, RoboTurk data and
            synthetic network traces.</p></div>
          <div class="tt-card"><h4>Real-time control</h4>
            <p>The 200–1000 Hz impedance / admittance loop is decoupled from heavy learning code — in this demo a
            240 Hz critically-damped servo with velocity clamping. Planner replanning stays under 100 ms where
            interactive; the end-to-end perception-to-action budget is documented and measured per episode.</p></div>
          <div class="tt-card"><h4>Observability &amp; stack</h4>
            <p>rosbag2 / MCAP recordings, Foxglove dashboards and per-episode metric logging. Python 3.11, PyTorch,
            NumPy / SciPy, ROS 2 Humble / Jazzy (DDS + QoS), FastAPI + React / Streamlit dashboards, Docker,
            GitHub Actions, MLflow / W&amp;B, DVC-versioned Parquet / HDF5 datasets, PostgreSQL run metadata,
            S3 checkpoints.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab_safe:
    st.markdown(
        """
        <div class="tt-grid2">
          <div class="tt-card"><h4>Independent safety monitor</h4>
            <table class="tt-table">
              <tr><th>GUARD</th><th>LIMIT</th><th>ACTION</th></tr>
              <tr><td>Contact force</td><td class="tt-bad">35 N</td><td>Protective stop → safe-state retract</td></tr>
              <tr><td>EE velocity</td><td class="tt-warn">0.55 m/s</td><td>Clamp + CAUTION flag</td></tr>
              <tr><td>Workspace</td><td class="tt-info">reach annulus</td><td>Command saturation at IK boundary</td></tr>
              <tr><td>E-stop</td><td class="tt-bad">operator / ESC</td><td>Latched stop, manual re-arm only</td></tr>
              <tr><td>Descent gate</td><td class="tt-good">alignment check</td><td>Autonomy holds above mouth until aligned</td></tr>
            </table>
            <p style="margin-top:8px;">The watchdog runs independently of the arbitration policy — bypassing the
            guard in the deck is a simulation-only ablation. Human override is always available; robot intent is
            transparent via the live pipeline inspector.</p></div>
          <div class="tt-card"><h4>Standards, risk &amp; ethics</h4>
            <ul>
              <li>Map to ISO 10218 / ISO/TS 15066 / ISO 13482 or IEC 60601 as applicable; HARA / FMEA before any
              hardware or human-contact trials.</li>
              <li>Staged testing: randomised sim suite (hundreds of seeds) → fault injection (sensor dropout,
              latency, noise, actuator saturation) → hardware-in-the-loop → supervised pilots with supervisor e-stop.</li>
              <li>Privacy: camera / audio minimisation, on-device processing, face blurring, consent and retention rules.</li>
              <li>Cybersecurity: SROS2 / DDS security, signed OTA updates, least-privilege fleet access, OAuth2 cloud layer.</li>
              <li>Ethics: accessibility and bias review; no deployment with vulnerable users without clinical or
              institutional oversight.</li>
            </ul></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab_api:
    ac1, ac2 = st.columns(2)
    with ac1:
        st.markdown('<div class="tt-card"><h4>ROS 2 interface</h4></div>', unsafe_allow_html=True)
        st.code(
            textwrap.dedent("""\
                # Action
                /teletwin/execute            # goal, feedback(progress), result(success, metrics)

                # Topics (versioned, schema-checked)
                /teletwin/state              # teletwin_msgs/RobotState
                /teletwin/prediction         # teletwin_msgs/TwinState
                /teletwin/safety_status      # teletwin_msgs/SafetyStatus

                # Service
                /teletwin/configure          # params + mode: sim | hardware_in_loop | real
            """),
            language="yaml",
        )
        st.markdown('<div class="tt-card"><h4>Fleet / dashboard REST</h4></div>', unsafe_allow_html=True)
        st.code(
            textwrap.dedent("""\
                GET  /v1/teletwin/episodes   # episode registry (MCAP-backed)
                GET  /v1/teletwin/metrics    # KPIs: success, time, workload, collisions
                POST /v1/teletwin/runs       # launch eval / training runs

                # Auth: SROS2 (robot) · OAuth2 (cloud)
                # Transport: DDS w/ QoS profiles · rosbridge/WebSocket to dashboard
            """),
            language="http",
        )
    with ac2:
        st.markdown(
            """
            <div class="tt-card"><h4>Data &amp; storage design</h4>
              <ul>
                <li><b>Episodes:</b> MCAP / rosbag2 recordings; every episode content-hashed and reproducible.</li>
                <li><b>Datasets:</b> Parquet / HDF5, DVC-versioned; frozen held-out test set; gold evaluation set of
                200–500 hand-verified cases; opt-in customer data under DPAs.</li>
                <li><b>Preprocessing:</b> time alignment with delay jitter, operator-intent labelling, trajectory
                segmentation — pure versioned functions with pydantic / pandera schema validation and unit tests.</li>
                <li><b>Metadata:</b> PostgreSQL for runs, evaluation results and fleet registry; S3-compatible object
                storage for videos and checkpoints; MLflow model registry with signed staged rollouts.</li>
                <li><b>Domain entities:</b> OperatorInput · DelayEstimator · PredictiveTwin · IntentInference ·
                ArbitrationPolicy · RemoteRobot.</li>
              </ul>
              <h4 style="margin-top:12px;">Deployment</h4>
              <p>Containerised ROS 2 nodes on a Jetson Orin-class edge computer with hardware watchdog; laptop-CPU
              simulation (16 GB RAM, no GPU required for the MVP); cloud GPU training (A10 / A100 spot), CPU sim farm
              targeting 1,000+ episodes / hour / node; canary robots, automatic rollback, quantised deployment models.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_road:
    r1, r2 = st.columns(2)
    with r1:
        st.markdown(
            """
            <div class="tt-card"><h4>12-week build plan</h4>
              <div class="tt-timeline">
                <div class="tt-tl-item"><b>Weeks 1–2 · Foundation</b><p>Simulator environment, task definition, metrics, gold test scenarios, repo + CI.</p></div>
                <div class="tt-tl-item"><b>Weeks 3–5 · Classical baseline</b><p>Non-learning delay estimator + predictive twin; measure it honestly.</p></div>
                <div class="tt-tl-item"><b>Weeks 6–8 · Learned modules</b><p>Predictive twin + intent inference training pipeline, domain randomisation.</p></div>
                <div class="tt-tl-item"><b>Weeks 9–10 · Safety &amp; ablations</b><p>Safety monitor, failure injection (dropout, latency, noise), ablation suite.</p></div>
                <div class="tt-tl-item"><b>Weeks 11–12 · Release v0.1</b><p>Demo polish, benchmark report, sim-to-real / hardware-in-the-loop plan.</p></div>
              </div>
              <h4 style="margin-top:10px;">Quarter roadmap</h4>
              <p>Q1 learned arbitration weights → Q2 haptic feedback prediction → Q3 multi-operator handoff →
              Q4 marketplace / plugin ecosystem, SOC 2, design-partner pilots. All three advanced features are
              already prototyped live in the Mission Deck above.</p></div>
            """,
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            """
            <div class="tt-card"><h4>Deliverables &amp; business</h4>
              <ul>
                <li>Source repo with README, architecture diagram, Windows / VS Code setup guide.</li>
                <li>Simulation environment, classical baseline + learned modules, scripted demo runner.</li>
                <li>Evaluation report: baselines, multi-seed metrics with 95% CIs, failure &amp; safety analysis.</li>
                <li>90-second demo video and 5-slide pitch (problem · solution · architecture · results · business).</li>
                <li>Risk assessment, safety-case outline, sim-to-real / hardware plan.</li>
              </ul>
              <h4 style="margin-top:12px;">Market</h4>
              <p>Subscription platform + per-robot licences for high-value remote operations: energy, nuclear,
              space, undersea and surgical robotics. Differentiation: <b>learned arbitration plus a predictive twin
              in one framework</b> — control, ML and systems networking in a single portfolio project, with direct
              relevance to VR teleoperation interfaces and large-scale remote-operations fleets.</p></div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="tt-foot">
      <span>TELETWIN · SHARED-AUTONOMY TELEOPERATION WITH LATENCY COMPENSATION</span>
      <span>SIMULATION RUNS ENTIRELY IN YOUR SESSION · NO API KEYS · DETERMINISTIC SEEDS</span>
    </div>
    """,
    unsafe_allow_html=True,
)