import proctor.ssl_bootstrap as _sslfix  # ensure HTTPS downloads use certifi

import os
import time
import cv2
import numpy as np
import streamlit as st

from proctor.face_auth import FaceAuthenticator
from proctor.monitor import ProctorMonitor
from proctor.utils import DATA_DIR, record_offences

st.set_page_config(page_title="Intelligent Exam Proctoring", layout="wide")

# Lightweight CSS for nicer monitor UI chips/metrics
st.markdown("""
<style>
.badge {display:inline-block;padding:6px 10px;border-radius:12px;margin-right:8px;font-weight:600;}
.badge.ok {background:#e7f8e7;color:#0f7b0f;}
.badge.warn {background:#fde7e7;color:#9b2222;}
.metric-box {background:#f7f7fa;border:1px solid #e2e3e9;border-radius:8px;padding:10px;margin-bottom:8px;}
</style>
""", unsafe_allow_html=True)

if "auth" not in st.session_state:
    try:
        st.session_state.auth = FaceAuthenticator(device="cpu")
    except Exception as e:
        st.session_state.auth = None
        st.warning(f"Face auth not initialized: {e}")
if "monitor" not in st.session_state:
    st.session_state.monitor = None
if "verified" not in st.session_state:
    st.session_state.verified = False
if "cam" not in st.session_state:
    st.session_state.cam = None
if "monitoring" not in st.session_state:
    st.session_state.monitoring = False
if "step" not in st.session_state:
    st.session_state.step = "1) Enroll"  # for programmatic navigation
# Programmatic navigation state (do not bind it to a widget key)
if "nav" not in st.session_state:
    st.session_state.nav = "1) Enroll"


def get_camera():
    if st.session_state.cam is None:
        st.session_state.cam = cv2.VideoCapture(0)
        st.session_state.cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        st.session_state.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return st.session_state.cam


def release_camera():
    if st.session_state.cam is not None:
        try:
            st.session_state.cam.release()
        except Exception:
            pass
        st.session_state.cam = None


st.title("Intelligent Exam Proctoring System")

# Sidebar navigation controlled via st.session_state.nav; radio has no key so we can set its index each run.
options = ["1) Enroll", "2) Authenticate", "3) Monitor"]
tab = st.sidebar.radio(
    "Steps", options, index=options.index(st.session_state.nav))

# Enroll
if tab.startswith("1"):
    st.subheader("Face Enrollment")
    name = st.text_input(
        "Enter your full name",
        value=("User" if not st.session_state.auth or not st.session_state.auth.has_profile()
               else st.session_state.auth.profile["name"])
    )
    col1, col2 = st.columns(2)
    with col1:
        enroll_btn = st.button("Capture and Enroll", type="primary")
    with col2:
        clear_btn = st.button("Clear Existing Profile")
    status = st.empty()
    frame_slot = st.empty()

    if clear_btn:
        # remove profile files
        try:
            os.remove(os.path.join(DATA_DIR, "face_embedding.npy"))
        except FileNotFoundError:
            pass
        try:
            os.remove(os.path.join(DATA_DIR, "profile.json"))
        except FileNotFoundError:
            pass
        try:
            st.session_state.auth = FaceAuthenticator(device="cpu")
        except Exception as e:
            st.session_state.auth = None
            status.warning(f"Face auth not initialized: {e}")
        st.session_state.verified = False
        status.info("Profile cleared.")

    if enroll_btn:
        if st.session_state.auth is None:
            try:
                st.session_state.auth = FaceAuthenticator(device="cpu")
            except Exception as e:
                status.error(f"Cannot initialize face auth: {e}")
                st.session_state.auth = None
        cam = get_camera()
        collected = []
        status.info(
            "Collecting 20 frames. Keep your face centered and still...")
        for i in range(30):
            ok, frame = cam.read()
            if not ok:
                continue
            # visualize
            frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                             channels="RGB", use_column_width=True)
            collected.append(frame)
            time.sleep(0.05)
        try:
            res = st.session_state.auth.enroll_from_frames(
                collected, user_name=name, min_samples=8)
            status.success(f"Enrolled with {res['samples_used']} samples. kindly proceed to Authenticate tab or Enroll another face.")
        except Exception as e:
            status.error(str(e))

# Authenticate
elif tab.startswith("2"):
    st.subheader("Authenticate with Face")
    info = st.empty()
    frame_slot = st.empty()
    col1, col2 = st.columns(2)
    with col1:
        start_btn = st.button("Start Camera")
    with col2:
        stop_btn = st.button("Stop Camera")

    if start_btn:
        get_camera()
    if stop_btn:
        release_camera()

    if not st.session_state.auth or not st.session_state.auth.has_profile():
        info.warning(
            "No profile enrolled or face auth not initialized. Go to Enroll tab first.")
    else:
        cam = st.session_state.cam
        if cam is None:
            info.info("Start the camera to authenticate.")
        else:
            sim_text = st.empty()
            auth_ok = False
            t0 = time.time()
            while time.time() - t0 < 15:
                ok, frame = cam.read()
                if not ok:
                    continue
                ok_auth, sim = st.session_state.auth.verify_frame(frame)
                sim_text.text(
                    f"Similarity: {sim:.3f}  | Threshold: {st.session_state.auth.profile['threshold']:.2f}")
                if ok_auth:
                    auth_ok = True
                    st.session_state.verified = True
                    # Auto-start monitoring and navigate to Monitor tab
                    if st.session_state.cam is None:
                        get_camera()
                    st.session_state.monitor = ProctorMonitor()
                    st.session_state.monitoring = True
                    # Set programmatic nav target and rerun (safe because radio has no key)
                    st.session_state.nav = "3) Monitor"
                    st.success(
                        f"Authenticated as {st.session_state.auth.profile['name']}. Redirecting to Monitor...")
                    st.rerun()  # was: st.experimental_rerun()
                    break
                frame_slot.image(cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)
                time.sleep(0.03)
            if not auth_ok and not st.session_state.verified:
                info.error("Authentication failed. Try again or re-enroll.")

# Monitor
else:
    st.subheader("Exam Monitoring")
    # Show authenticated user prominently
    user_name = st.session_state.auth.profile["name"] if (
        st.session_state.auth and st.session_state.auth.has_profile()) else "Unknown"
    st.markdown(
        f"<div class='badge ok'>User: {user_name}</div>", unsafe_allow_html=True)

    if not st.session_state.verified:
        st.warning("Please authenticate first.")
    col1, col2, col3 = st.columns(3)
    with col1:
        start_btn = st.button("Start Monitoring", type="primary")
    with col2:
        stop_btn = st.button("Stop Monitoring")
    with col3:
        reset_btn = st.button("Reset Counters")
    log = st.empty()
    frame_slot = st.empty()
    metrics = st.empty()

    if reset_btn and st.session_state.monitor:
        st.session_state.monitor.counters = {
            "away_events": 0, "multi_face_events": 0, "phone_events": 0, "book_events": 0}

    if start_btn:
        if st.session_state.cam is None:
            get_camera()
        st.session_state.monitor = ProctorMonitor()
        st.session_state.monitoring = True

    if stop_btn:
        # Persist offences to JSON for the authenticated user
        if st.session_state.monitor and st.session_state.auth and st.session_state.auth.has_profile():
            try:
                record_offences(
                    st.session_state.auth.profile["name"], st.session_state.monitor.counters)
                st.success("Monitoring results saved.")
            except Exception as e:
                st.error(f"Failed to save results: {e}")
        st.session_state.monitoring = False
        release_camera()

    # Live monitor view with nicer metrics and badges
    if st.session_state.monitoring:
        cam = st.session_state.cam
        mon = st.session_state.monitor
        if cam is None or mon is None:
            st.session_state.monitoring = False
        else:
            # metrics header (create fixed placeholders to avoid duplication)
            mcol1, mcol2, mcol3, mcol4 = st.columns(4)
            m1 = mcol1.empty()
            m2 = mcol2.empty()
            m3 = mcol3.empty()
            m4 = mcol4.empty()
            while st.session_state.monitoring:
                ok, frame = cam.read()
                if not ok:
                    continue
                annotated, info = mon.process_frame(frame)
                frame_slot.image(cv2.cvtColor(
                    annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)

                # update metrics in-place via placeholders
                m1.metric("Away events", info["counters"]["away_events"])
                m2.metric("Multi-face events",
                          info["counters"]["multi_face_events"])
                m3.metric("Phone events", info["counters"]["phone_events"])
                m4.metric("Book events", info["counters"]["book_events"])

                # status chips
                badges = []
                if info["away_now"]:
                    badges.append(
                        "<span class='badge warn'>Looking away</span>")
                else:
                    badges.append("<span class='badge ok'>Focused</span>")
                if info["face_count"] > 1:
                    badges.append(
                        "<span class='badge warn'>Multiple faces</span>")
                if info["phone_present"]:
                    badges.append(
                        "<span class='badge warn'>Phone detected</span>")
                if info["book_present"]:
                    badges.append(
                        "<span class='badge warn'>Book detected</span>")
                log.markdown(" ".join(badges), unsafe_allow_html=True)

                # keep UI responsive
                time.sleep(0.03)
