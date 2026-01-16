import proctor.ssl_bootstrap as _sslfix  # ensure HTTPS downloads use certifi

import os
import time
import cv2
import numpy as np
import streamlit as st

from proctor.face_auth import FaceAuthenticator
from proctor.monitor import ProctorMonitor
from proctor.utils import DATA_DIR  # removed record_offences import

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
# Add exam + results state
if "exam_questions" not in st.session_state:
    st.session_state.exam_questions = [
        {"question": "Which data structure uses LIFO?",
         "options": ["Queue", "Stack", "Linked List", "Heap"], "answer": 1},
        {"question": "What does HTTP stand for?",
         "options": ["HyperText Transfer Protocol", "High Transfer Text Protocol",
                     "HyperTransfer Text Process", "Host Transfer Type Protocol"], "answer": 0},
        {"question": "Which of these is NOT a Python built-in type?",
         "options": ["dict", "set", "tuple", "tree"], "answer": 3},
        {"question": "Big-O of binary search on a sorted array is:",
         "options": ["O(n)", "O(log n)", "O(n log n)", "O(1)"], "answer": 1},
        {"question": "SQL keyword to filter rows is:",
         "options": ["GROUP BY", "WHERE", "ORDER BY", "JOIN"], "answer": 1},
    ]
if "exam_answers" not in st.session_state:
    st.session_state.exam_answers = {}  # idx -> selected option string
if "exam_submitted" not in st.session_state:
    st.session_state.exam_submitted = False
if "exam_score" not in st.session_state:
    st.session_state.exam_score = None
if "exam_total" not in st.session_state:
    st.session_state.exam_total = len(st.session_state.exam_questions)
if "result_counters" not in st.session_state:
    st.session_state.result_counters = None
# NEW: durations snapshot holder
if "result_durations" not in st.session_state:
    st.session_state.result_durations = None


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
options = ["1) Enroll", "2) Authenticate", "3) Monitor", "4) Results"]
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
            status.success(
                f"Enrolled with {res['samples_used']} samples. kindly proceed to Authenticate tab or Enroll another face.")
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
                    st.session_state.nav = "3) Monitor"
                    st.success(
                        f"Authenticated as {st.session_state.auth.profile['name']}. Redirecting to Monitor...")
                    st.rerun()
                    break
                frame_slot.image(cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)
                time.sleep(0.03)
            if not auth_ok and not st.session_state.verified:
                info.error("Authentication failed. Try again or re-enroll.")

# Monitor
elif tab.startswith("3"):
    st.subheader("Exam Monitoring")
    # Show authenticated user prominently
    user_name = st.session_state.auth.profile["name"] if (
        st.session_state.auth and st.session_state.auth.has_profile()) else "Unknown"
    st.markdown(
        f"<div class='badge ok'>User: {user_name}</div>", unsafe_allow_html=True)

    if not st.session_state.verified:
        st.warning("Please authenticate first.")

    # Auto-start monitoring if verified and not already running
    if st.session_state.verified and not st.session_state.monitoring:
        if st.session_state.cam is None:
            get_camera()
        if st.session_state.monitor is None:
            st.session_state.monitor = ProctorMonitor()
        st.session_state.monitoring = True

    # Side-by-side layout: left = exam UI, right = monitoring feed + metrics
    # Make monitoring area bigger
    left_col, right_col = st.columns([2, 3])

    # Exam UI
    with left_col:
        st.markdown("### Examination")
        # Render questions as radios; persist choices in session_state
        for idx, q in enumerate(st.session_state.exam_questions):
            key = f"exam_q_{idx}"
            selected = st.radio(q["question"], q["options"], key=key, index=q["options"].index(
                st.session_state.exam_answers[idx]) if idx in st.session_state.exam_answers else 0)
            st.session_state.exam_answers[idx] = selected
        submit_btn = st.button("Submit Exam & Finish", type="primary")

    # Live monitor view with nicer metrics and badges (in right column)
    with right_col:
        log = st.empty()
        frame_slot = st.empty()

    # Submit exam: compute score, snapshot monitoring counters, stop monitoring, release the camera, and redirect to Results
    if submit_btn:
        correct = 0
        for idx, q in enumerate(st.session_state.exam_questions):
            sel = st.session_state.exam_answers.get(idx)
            try:
                sel_idx = q["options"].index(sel) if sel is not None else -1
            except ValueError:
                sel_idx = -1
            if sel_idx == q["answer"]:
                correct += 1
        st.session_state.exam_score = correct
        st.session_state.exam_submitted = True
        # Stop monitoring and snapshot counters
        if st.session_state.monitor:
            st.session_state.result_counters = dict(
                st.session_state.monitor.counters)
            # NEW: snapshot durations
            st.session_state.result_durations = dict(
                st.session_state.monitor.durations)
        st.session_state.monitoring = False
        release_camera()
        st.session_state.nav = "4) Results"
        st.rerun()

    # Run live monitoring loop in right_col
    if st.session_state.monitoring:
        cam = st.session_state.cam
        mon = st.session_state.monitor
        if cam is None or mon is None:
            st.session_state.monitoring = False
        else:
            mcol1, mcol2, mcol3, mcol4 = right_col.columns(4)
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

                # update metrics in-place via placeholders (user-friendly names)
                m1.metric("Looking away", info["counters"]["away_events"])
                m2.metric("Multiple faces detected",
                          info["counters"]["multi_face_events"])
                m3.metric("Phone detected", info["counters"]["phone_events"])
                m4.metric("Book detected", info["counters"]["book_events"])

                # status chips
                badges = []
                if info["away_now"]:
                    badges.append(
                        "<span class='badge warn'>Looking away</span>")
                else:
                    badges.append("<span class='badge ok'>Focused</span>")
                if info["face_count"] > 1:
                    badges.append(
                        "<span class='badge warn'>Multiple faces detected</span>")
                if info["phone_present"]:
                    badges.append(
                        "<span class='badge warn'>Phone detected</span>")
                if info["book_present"]:
                    badges.append(
                        "<span class='badge warn'>Book detected</span>")
                log.markdown(" ".join(badges), unsafe_allow_html=True)

                time.sleep(0.03)

# Results
elif tab.startswith("4"):
    st.subheader("Exam & Monitoring Results")
    user_name = st.session_state.auth.profile["name"] if (
        st.session_state.auth and st.session_state.auth.has_profile()) else "Unknown"
    st.markdown(
        f"<div class='badge ok'>User: {user_name}</div>", unsafe_allow_html=True)

    # Exam summary (no per-question breakdown)
    st.markdown("### Exam Summary")
    if st.session_state.exam_score is not None:
        st.success(
            f"Score: {st.session_state.exam_score} / {st.session_state.exam_total}")
    else:
        st.info("No exam submission found.")

    # Monitoring summary (user-friendly names)
    st.markdown("### Monitoring Summary")
    counters = st.session_state.result_counters or {}
    ccol1, ccol2, ccol3, ccol4 = st.columns(4)
    ccol1.metric("Looking away", counters.get("away_events", 0))
    ccol2.metric("Multiple faces detected",
                 counters.get("multi_face_events", 0))
    ccol3.metric("Phone detected", counters.get("phone_events", 0))
    ccol4.metric("Book detected", counters.get("book_events", 0))

    # NEW: human-readable durations
    durs = st.session_state.result_durations or {}
    away_sec = int(durs.get("away_seconds", 0))
    multi_sec = int(durs.get("multi_face_seconds", 0))
    phone_sec = int(durs.get("phone_seconds", 0))
    book_sec = int(durs.get("book_seconds", 0))
    st.write(f"Looked away for ~ {away_sec} seconds.")
    st.write(f"Multiple faces detected for ~ {multi_sec} seconds.")
    st.write(f"Phone detected for ~ {phone_sec} seconds.")
    st.write(f"Book detected for ~ {book_sec} seconds.")

    st.button("Go to Monitor", on_click=lambda: st.session_state.update(
        {"nav": "3) Monitor"}))
