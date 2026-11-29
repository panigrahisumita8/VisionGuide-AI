
import os
import json
import time
import uuid
import html
import threading
from collections import deque

import av
import cv2
import streamlit as st
import streamlit.components.v1 as components

from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode
)

from ultralytics import YOLO


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="VisionGuide AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = os.getenv(
    "VISIONGUIDE_MODEL",
    "weights.pt"
)

IMAGE_SIZE = 576
DEFAULT_CONFIDENCE = 0.25
IOU_THRESHOLD = 0.45

MAX_DETECTIONS = 60

VOICE_COOLDOWN = 5
STABILITY_REQUIRED = 2

MIN_BOX_AREA_RATIO = 0.003

MAX_SPEECH_QUEUE = 100

FIREBASE_ID = "G-XSHL6SPZ9G"

SILENT_CLASSES = {
    "bottle",
    "cup",
    "sink",
    "mouse",
    "pen",
    "tubelight",
    "mobile",
    "mobile phone",
    "cell phone",
    "cellphone",
    "smartphone",
    "phone"
}


# ============================================================
# THEME
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #0b1020;
        color: #e5e7eb;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
    }

    [data-testid="stHeader"] {
        background-color: #0b1020;
    }

    h1, h2, h3, h4 {
        color: #f8fafc !important;
    }

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] span,
    label {
        color: #e5e7eb;
    }

    .vg-header {
        background: linear-gradient(
            120deg,
            #111827,
            #172554
        );
        padding: 24px;
        border-radius: 16px;
        border: 1px solid #334155;
        margin-bottom: 20px;
    }

    .vg-title {
        color: #60a5fa;
        font-size: 34px;
        font-weight: 800;
    }

    .vg-subtitle {
        color: #cbd5e1;
        font-size: 15px;
    }

    .vg-object {
        background: #1e293b;
        border: 1px solid #334155;
        padding: 12px;
        border-radius: 10px;
        margin-bottom: 8px;
        color: #f8fafc;
    }

    .vg-announcement {
        background: #172554;
        border: 1px solid #2563eb;
        border-radius: 12px;
        padding: 18px;
        color: white;
        font-size: 19px;
    }

    [data-testid="stMetric"] {
        background: #111827;
        border: 1px solid #334155;
        padding: 14px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #cbd5e1;
    }

    [data-testid="stMetricValue"] {
        color: #60a5fa;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# FIREBASE ANALYTICS
# ============================================================

st.html(
    f"""
    <script>
    (() => {{

        if (window.__vgAnalyticsLoaded) return;

        window.__vgAnalyticsLoaded = true;

        const script = document.createElement("script");

        script.async = true;

        script.src =
            "https://www.googletagmanager.com/gtag/js?id={FIREBASE_ID}";

        document.head.appendChild(script);

        window.dataLayer = window.dataLayer || [];

        function gtag() {{
            window.dataLayer.push(arguments);
        }}

        window.gtag = gtag;

        gtag("js", new Date());

        gtag("config", "{FIREBASE_ID}");

    }})();
    </script>
    """,
    unsafe_allow_javascript=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="vg-header">
        <div class="vg-title">👁️ VisionGuide AI</div>
        <div class="vg-subtitle">
            Real-time AI object detection and nearest-object voice assistance
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ VisionGuide Settings")

confidence = st.sidebar.slider(
    "Detection confidence",
    min_value=0.10,
    max_value=0.90,
    value=DEFAULT_CONFIDENCE,
    step=0.05
)

voice_enabled = st.sidebar.toggle(
    "Voice announcements",
    value=True
)

show_boxes = st.sidebar.toggle(
    "Show bounding boxes",
    value=True
)

st.sidebar.markdown("---")

st.sidebar.write("Image size: 576 × 576")
st.sidebar.write("Announcement interval: 5 seconds")
st.sidebar.write("Nearest object: Bounding-box estimate")

st.sidebar.caption(
    "Lower confidence may detect more objects "
    "but can also increase false detections."
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model(path):
    return YOLO(path)


if not os.path.exists(MODEL_PATH):

    st.error(
        f"Model not found: {MODEL_PATH}. "
        "Upload weights.pt to your GitHub repository."
    )

    st.stop()


try:

    model = load_model(MODEL_PATH)

except Exception as error:

    st.error(
        f"Unable to load model: {error}"
    )

    st.stop()


class_names = model.names

if isinstance(class_names, list):

    class_names = dict(
        enumerate(class_names)
    )


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def is_silent(name):

    normalized = (
        name.lower()
        .strip()
        .replace("_", " ")
        .replace("-", " ")
    )

    return normalized in SILENT_CLASSES


def get_position(x1, x2, width):

    center = (x1 + x2) / 2

    if center < width / 3:
        return "left"

    if center > width * 2 / 3:
        return "right"

    return "centre"


def find_nearest_object(
    detections,
    frame_width,
    frame_height
):

    frame_area = frame_width * frame_height

    candidates = []

    for item in detections:

        if is_silent(item["name"]):
            continue

        x1, y1, x2, y2 = item["box"]

        box_width = max(0, x2 - x1)
        box_height = max(0, y2 - y1)

        box_area = box_width * box_height

        area_ratio = box_area / frame_area

        if area_ratio < MIN_BOX_AREA_RATIO:
            continue

        candidate = dict(item)

        candidate["area_ratio"] = area_ratio

        candidates.append(candidate)

    if not candidates:
        return None

    return max(
        candidates,
        key=lambda item: item["area_ratio"]
    )


# ============================================================
# PERSISTENT BROWSER SPEECH ENGINE
# ============================================================

st.html(
    """
    <div style="
        background:#111827;
        border:1px solid #334155;
        padding:14px;
        border-radius:12px;
        margin-bottom:15px;
    ">

        <button
            id="vg-enable-voice"
            style="
                background:#2563eb;
                color:white;
                border:0;
                padding:11px 18px;
                border-radius:8px;
                cursor:pointer;
                font-weight:bold;
            ">
            🔊 Enable Voice Announcements
        </button>

        <span
            id="vg-voice-status"
            style="
                color:#cbd5e1;
                margin-left:12px;
            ">
            Voice not enabled
        </span>

    </div>

    <script>
    (() => {

        if (window.__vgSpeechInitialized) return;

        window.__vgSpeechInitialized = true;

        window.__vgSpeechQueue = [];
        window.__vgSpeechIds = new Set();

        window.__vgSpeechUnlocked = false;
        window.__vgSpeechActive = false;


        window.__vgEnqueueSpeech = function(items) {

            if (!Array.isArray(items)) return;

            items.forEach(item => {

                if (!item || !item.id || !item.message) return;

                if (window.__vgSpeechIds.has(item.id)) return;

                window.__vgSpeechIds.add(item.id);

                window.__vgSpeechQueue.push(item);

            });

            processQueue();
        };


        function processQueue() {

            if (!window.__vgSpeechUnlocked) return;

            if (window.__vgSpeechActive) return;

            if (!window.speechSynthesis) return;

            if (window.__vgSpeechQueue.length === 0) return;

            const item = window.__vgSpeechQueue.shift();

            window.__vgSpeechActive = true;

            const utterance =
                new SpeechSynthesisUtterance(item.message);

            utterance.lang = "en-US";
            utterance.rate = 1.0;
            utterance.pitch = 1.0;
            utterance.volume = 1.0;

            let finished = false;

            function finish() {

                if (finished) return;

                finished = true;

                window.__vgSpeechActive = false;

                setTimeout(processQueue, 300);
            }

            utterance.onend = finish;

            utterance.onerror = finish;

            window.speechSynthesis.resume();

            window.speechSynthesis.speak(utterance);

            setTimeout(() => {

                if (!finished) {

                    window.speechSynthesis.cancel();

                    finish();
                }

            }, 20000);
        }


        document.addEventListener("click", function(event) {

            const button = event.target.closest(
                "#vg-enable-voice"
            );

            if (!button) return;

            const status = document.getElementById(
                "vg-voice-status"
            );

            if (!window.speechSynthesis) {

                status.textContent =
                    "Speech is not supported by this browser.";

                return;
            }

            window.__vgSpeechUnlocked = true;

            const test = new SpeechSynthesisUtterance(
                "VisionGuide voice enabled"
            );

            test.lang = "en-US";

            test.onend = () => {

                status.textContent =
                    "Voice announcements active";

                processQueue();
            };

            test.onerror = () => {

                status.textContent =
                    "Browser speech error. Check audio settings.";
            };

            window.speechSynthesis.cancel();

            window.speechSynthesis.speak(test);

        });

    })();
    </script>
    """,
    unsafe_allow_javascript=True
)


# ============================================================
# VISIONGUIDE PROCESSOR
# ============================================================

class VisionGuideProcessor:

    def __init__(self):

        self.model = model

        self.confidence = confidence

        self.show_boxes = show_boxes

        self.lock = threading.Lock()

        self.latest_frame = None

        self.latest_detections = []

        self.nearest_object = None

        self.last_announcement = (
            "Waiting for objects..."
        )

        self.speech_queue = deque(
            maxlen=MAX_SPEECH_QUEUE
        )

        self.announcement_times = {}

        self.stability = {}

        self.last_inference_time = 0

        self.last_update = 0

        self.error = None

        self.running = True

        self.last_nearest_key = None

        self.nearest_stable_count = 0

        self.worker = threading.Thread(
            target=self.detection_worker,
            daemon=True
        )

        self.worker.start()


    # --------------------------------------------------------
    # RECEIVE CAMERA FRAME
    # --------------------------------------------------------

    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

        with self.lock:

            self.latest_frame = image.copy()

            detections = list(
                self.latest_detections
            )

        if self.show_boxes:

            for item in detections:

                x1, y1, x2, y2 = item["box"]

                label = (
                    f'{item["name"]} '
                    f'{item["confidence"]:.0%}'
                )

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    image,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


    # --------------------------------------------------------
    # DETECTION WORKER
    # --------------------------------------------------------

    def detection_worker(self):

        while self.running:

            try:

                with self.lock:

                    if self.latest_frame is None:

                        frame = None

                    else:

                        frame = self.latest_frame.copy()

                        self.latest_frame = None

                if frame is None:

                    time.sleep(0.02)

                    continue

                start = time.perf_counter()

                results = self.model.predict(
                    source=frame,
                    imgsz=IMAGE_SIZE,
                    conf=self.confidence,
                    iou=IOU_THRESHOLD,
                    max_det=MAX_DETECTIONS,
                    verbose=False,
                    device="cpu"
                )

                inference_time = (
                    time.perf_counter() - start
                )

                result = results[0]

                detections = []

                frame_width = frame.shape[1]
                frame_height = frame.shape[0]

                current_time = time.monotonic()

                if result.boxes is not None:

                    for box in result.boxes:

                        class_id = int(
                            box.cls[0].item()
                        )

                        score = float(
                            box.conf[0].item()
                        )

                        name = str(
                            class_names.get(
                                class_id,
                                f"Object {class_id}"
                            )
                        )

                        x1, y1, x2, y2 = (
                            box.xyxy[0].tolist()
                        )

                        position = get_position(
                            x1,
                            x2,
                            frame_width
                        )

                        detections.append({

                            "class_id": class_id,

                            "name": name,

                            "confidence": score,

                            "position": position,

                            "box": (
                                int(x1),
                                int(y1),
                                int(x2),
                                int(y2)
                            )

                        })


                # FIND THE NEAREST ELIGIBLE OBJECT

                nearest = find_nearest_object(
                    detections,
                    frame_width,
                    frame_height
                )

                if nearest is not None:

                    nearest_key = (
                        nearest["class_id"],
                        nearest["position"]
                    )

                    if nearest_key == self.last_nearest_key:

                        self.nearest_stable_count += 1

                    else:

                        self.last_nearest_key = nearest_key

                        self.nearest_stable_count = 1

                    if (
                        self.nearest_stable_count
                        >= STABILITY_REQUIRED
                    ):

                        last_spoken = (
                            self.announcement_times.get(
                                nearest_key,
                                0
                            )
                        )

                        if (
                            current_time - last_spoken
                            >= VOICE_COOLDOWN
                        ):

                            message = (
                                f"Nearest object is "
                                f"{nearest['name']} "
                                f"on your {nearest['position']}"
                            )

                            speech_item = {

                                "id": str(uuid.uuid4()),

                                "message": message

                            }

                            with self.lock:

                                self.speech_queue.append(
                                    speech_item
                                )

                                self.last_announcement = message

                            self.announcement_times[
                                nearest_key
                            ] = current_time

                else:

                    self.last_nearest_key = None

                    self.nearest_stable_count = 0


                # SAVE DETECTION RESULTS

                with self.lock:

                    self.latest_detections = detections

                    self.nearest_object = nearest

                    self.last_inference_time = (
                        inference_time
                    )

                    self.last_update = current_time

                    self.error = None


            except Exception as error:

                with self.lock:

                    self.error = str(error)

                time.sleep(0.3)


    # --------------------------------------------------------
    # SNAPSHOT
    # --------------------------------------------------------

    def snapshot(self):

        with self.lock:

            detections = list(
                self.latest_detections
            )

            nearest = (
                dict(self.nearest_object)
                if self.nearest_object
                else None
            )

            announcement = (
                self.last_announcement
            )

            speech_items = list(
                self.speech_queue
            )

            self.speech_queue.clear()

            inference_time = (
                self.last_inference_time
            )

            error = self.error

        return {

            "detections": detections,

            "nearest": nearest,

            "announcement": announcement,

            "speech_items": speech_items,

            "inference_time": inference_time,

            "error": error

        }


# ============================================================
# CAMERA
# ============================================================

st.markdown("## 📷 Live Camera Detection")

ctx = webrtc_streamer(
    key="visionguide-camera",

    mode=WebRtcMode.SENDRECV,

    video_processor_factory=VisionGuideProcessor,

    media_stream_constraints={
        "video": True,
        "audio": False
    },

    async_processing=True,

    rtc_configuration={
        "iceServers": [
            {
                "urls": [
                    "stun:stun.l.google.com:19302"
                ]
            }
        ]
    }
)

st.caption(
    "Allow camera access and press START."
)


# ============================================================
# LIVE DASHBOARD
# ============================================================

if ctx.video_processor:

    @st.fragment(run_every=1.0)
    def live_dashboard():

        processor = ctx.video_processor

        data = processor.snapshot()

        detections = data["detections"]

        nearest = data["nearest"]

        speech_items = data["speech_items"]

        # SEND SPEECH TO PERSISTENT BROWSER QUEUE

        if voice_enabled and speech_items:

            payload = json.dumps(speech_items)

            st.html(
                f"""
                <script>
                if (window.__vgEnqueueSpeech) {{

                    window.__vgEnqueueSpeech(
                        {payload}
                    );

                }}
                </script>
                """,
                unsafe_allow_javascript=True
            )

        if data["error"]:

            st.error(
                f"Detection error: {data['error']}"
            )

        # METRICS

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Detected objects",
                len(detections)
            )

        with col2:

            st.metric(
                "Model classes",
                len(class_names)
            )

        with col3:

            inference = data["inference_time"]

            fps = (
                1 / inference
                if inference > 0
                else 0
            )

            st.metric(
                "Inference FPS",
                f"{fps:.1f}"
            )

        st.markdown("---")

        # NEAREST OBJECT

        st.markdown(
            "### 🎯 Nearest detected object"
        )

        if nearest:

            nearest_name = html.escape(
                nearest["name"]
            )

            nearest_position = nearest["position"]

            nearest_confidence = (
                nearest["confidence"]
            )

            nearest_area = (
                nearest["area_ratio"] * 100
            )

            st.markdown(
                f"""
                <div class="vg-announcement">

                    <h3>{nearest_name}</h3>

                    Position: {nearest_position}

                    <br>

                    Confidence: {nearest_confidence:.0%}

                    <br>

                    Relative image area: {nearest_area:.1f}%

                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.info(
                "No eligible nearest object detected."
            )

        # LATEST VOICE ANNOUNCEMENT

        st.markdown(
            "### 🔊 Latest voice announcement"
        )

        announcement = html.escape(
            data["announcement"]
        )

        st.markdown(
            f"""
            <div class="vg-object">
                {announcement}
            </div>
            """,
            unsafe_allow_html=True
        )

        # ALL DETECTIONS

        st.markdown(
            "### 📦 All detected objects"
        )

        if detections:

            for item in detections:

                name = html.escape(
                    item["name"]
                )

                position = item["position"]

                score = item["confidence"]

                st.markdown(
                    f"""
                    <div class="vg-object">

                        <b>{name}</b>

                        <br>

                        Position: {position}

                        <br>

                        Confidence: {score:.0%}

                    </div>
                    """,
                    unsafe_allow_html=True
                )

        else:

            st.info(
                "No objects detected yet."
            )

    live_dashboard()

else:

    st.info(
        "Start the camera to begin detection."
    )


# ============================================================
# TRAINED MODEL CLASSES
# ============================================================

with st.expander(
    "🧠 View trained model classes"
):

    st.caption(
        "Classes loaded directly from weights.pt."
    )

    columns = st.columns(3)

    for index, (class_id, name) in enumerate(
        class_names.items()
    ):

        with columns[index % 3]:

            st.write(
                f"**{class_id}** · {name}"
            )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <br>

    <div style="
        text-align:center;
        color:#94a3b8;
        padding:20px;
        border-top:1px solid #334155;
    ">

        <b>VisionGuide AI</b>

        <br>

        Experimental AI-powered object recognition prototype.

        <br><br>

        Nearest-object selection uses apparent bounding-box size,
        not measured physical distance.

        <br>

        Do not use this app as a replacement for mobility aids
        or human assistance.

    </div>
    """,
    unsafe_allow_html=True
)
