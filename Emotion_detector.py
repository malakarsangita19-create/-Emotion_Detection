# =========================
# IMPORT LIBRARIES
# =========================
import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import mediapipe as mp
import pandas as pd

# =========================
# SESSION STATE
# =========================
if "emotion_history" not in st.session_state:
    st.session_state.emotion_history = []

# =========================
# LOAD MODEL
# =========================
model = load_model("emotion_model.h5", compile=False)
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# =========================
# EMOTION CONFIG
# =========================
emotion_labels = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
    "Confused",
    "Shocked",
    "Sleepy",
    "Thinking"
]

emotion_emojis = {
    "Angry": "😡",
    "Happy": "😄",
    "Sad": "😢",
    "Surprise": "😲",
    "Neutral": "😐",
    "Fear": "😨",
    "Disgust": "🤢",
    "Confused": "🤨",
    "Shocked": "😱",
    "Sleepy": "😴",
    "Thinking": "🤔"
}

emotion_colors = {
    "Angry": "#ff4d4d",
    "Happy": "#00ff99",
    "Sad": "#3399ff",
    "Surprise": "#ffcc00",
    "Neutral": "#aaaaaa",
    "Fear": "#ff66cc",
    "Disgust": "#99cc00",
    "Confused": "#b388ff",
    "Shocked": "#ff5252",
    "Sleepy": "#80cbc4",
    "Thinking": "#64b5f6"
}
emotion_music = {
    "Happy": "https://www.youtube.com/watch?v=ZbZSe6N_BXs",
    "Sad": "https://www.youtube.com/watch?v=ho9rZjlsyYY",
    "Angry": "https://www.youtube.com/watch?v=04854XqcfCY",
    "Neutral": "https://www.youtube.com/watch?v=2OEL4P1Rz04"
}

emotion_tips = {
    "Happy": "Keep smiling 😄",
    "Sad": "Try listening to your favorite music 🎵",
    "Angry": "Take deep breaths 🧘",
    "Fear": "Stay calm 🌈",
    "Surprise": "Unexpected 😲",
    "Neutral": "Relaxed 😐",
    "Disgust": "Take a break 🌿",
    "Confused": "Take a moment to think clearly 🤔",
    "Sleepy": "Maybe you need some rest 😴",
    "Shocked": "That was unexpected 😱",
    "Thinking": "Deep in thought 🤔"
}

# =========================
# MEDIAPIPE
# =========================
mp_face_detection = mp.solutions.face_detection

# Better for close/small faces
face_detector = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.15
)

# Backup detector for tiny/grayscale faces
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# =========================
# FACE TRACKING
# =========================
face_id_counter = 0
tracked_faces = {}

def get_face_id(x, y):
    global face_id_counter
    for fid, (fx, fy) in tracked_faces.items():
        if abs(fx - x) < 50 and abs(fy - y) < 50:
            tracked_faces[fid] = (x, y)
            return fid
    face_id_counter += 1
    tracked_faces[face_id_counter] = (x, y)
    return face_id_counter

# =========================
# UI STYLE
# =========================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(-45deg, #020617, #0f172a, #1e293b);
}
.title {
    text-align:center;
    font-size:40px;
    color:white;
}
            
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020617, #0f172a);
    padding: 20px;
    border-right: 1px solid rgba(255,255,255,0.05);
}

section[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

/* Sidebar radio buttons */
.stRadio > div {
    gap: 10px;
}

.stRadio label {
    background: rgba(255,255,255,0.05);
    padding: 10px;
    border-radius: 10px;
    transition: 0.2s;
}

.stRadio label:hover {
    background: rgba(56,189,248,0.2);
}

</style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================
st.markdown("<div class='title'>SentioVision AI</div>", unsafe_allow_html=True)
st.write("### Real-time Emotion Intelligence System")

# =========================
# LIVE STATS
# =========================
st.markdown("### 📊 Live Stats")
col1, col2 = st.columns(2)

with col1:
    st.metric("Frames Processed", len(st.session_state.emotion_history))

with col2:
    if st.session_state.emotion_history:
        avg = sum(st.session_state.emotion_history)/len(st.session_state.emotion_history)
        st.metric("Avg Confidence", f"{avg:.1f}%")

# =========================
# SIDEBAR
# =========================

st.sidebar.markdown("## 🎛️ Select Mode")

mode_map = {
    "🖼️ Image": "Image",
    "📸 Webcam": "Webcam",
    "🎥 Live Video": "Live Video",
    "🎥 Upload Video": "Upload Video"
}

selected_mode = st.sidebar.radio(
    "",
    list(mode_map.keys())
)

mode = mode_map[selected_mode]

# =========================
# PREDICT FUNCTION
# =========================

def predict_face(face_img):
    """
    Processes a face crop for the model.
    Fixes: Resizes to 224x224, converts to 3-channel RGB, 
    and defines custom emotion math before usage.
    """
    
    # 1. Resize to the 224x224 expected by your specific model
    face = cv2.resize(face_img, (224, 224))
    
    # 2. Handle Channels: If face is grayscale (1 channel), convert to RGB (3 channels)
    # Most pre-trained weights (MobileNet/ResNet) require 3 channels.
    if len(face.shape) == 2:  # Shape is (224, 224)
        face = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB)
    elif face.shape[2] == 1:  # Shape is (224, 224, 1)
        face = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB)

    # 3. Normalize and add batch dimension -> (1, 224, 224, 3)
    face = face / 255.0
    face = np.expand_dims(face, axis=0)

    # 4. Get base predictions (The 7 standard emotions)
    base_pred = model.predict(face, verbose=0)[0]

    # Map the base indices (Ensure these match your model's training order!)
    angry    = base_pred[0]
    disgust  = base_pred[1]
    fear     = base_pred[2]
    happy    = base_pred[3]
    sad      = base_pred[4]
    surprise = base_pred[5]
    neutral  = base_pred[6]

    # 5. Calculate CUSTOM EMOTIONS (Fixed NameError)
    # These are calculated based on weights of the primary 7 emotions
    confused = (surprise * 0.4 + fear * 0.3 + neutral * 0.3)
    shocked  = (surprise * 0.7 + fear * 0.3)
    sleepy   = (neutral * 0.6 + sad * 0.4)
    thinking = (neutral * 0.7 + surprise * 0.3)

    # 6. Combine all 11 probabilities into a single array
    probs = np.array([
        angry,
        disgust,
        fear,
        happy,
        sad,
        surprise,
        neutral,
        confused,
        shocked,
        sleepy,
        thinking
    ])

    # 7. Identify the strongest emotion
    idx = np.argmax(probs)
    emotion = emotion_labels[idx]
    confidence = probs[idx] * 100

    return emotion, confidence, probs
# =========================
# RESULT DISPLAY
# =========================
def show_result(emotion, confidence, probs):

    emoji = emotion_emojis[emotion]
    color = emotion_colors[emotion]

    st.session_state.emotion_history.append(confidence)

    # 🎨 Dynamic Background
    st.markdown(f"""
    <style>
    .stApp {{
        background: radial-gradient(circle, {color}22, #020617);
    }}
    </style>
    """, unsafe_allow_html=True)

    # 😄 Animated Emoji
    st.markdown(f"""
    <h2 style="color:{color}; animation:pulse 1s infinite;">
    {emoji} {emotion}
    </h2>

    <style>
    @keyframes pulse {{
        0% {{transform:scale(1);}}
        50% {{transform:scale(1.2);}}
        100% {{transform:scale(1);}}
    }}
    </style>
    """, unsafe_allow_html=True)

    st.write(f"Confidence: {confidence:.2f}%")

    # ⚠️ Accuracy Warning
    if confidence < 40:
        st.warning("⚠️ Low confidence prediction")
    elif confidence > 80:
        st.success("✅ High confidence prediction")

    st.progress(int(confidence))

    # 📊 Breakdown
    st.markdown("### 📊 Emotion Breakdown")
    for i, e in enumerate(emotion_labels):
        val = probs[i]*100
        st.write(f"{emotion_emojis[e]} {e}: {val:.2f}%")
        st.progress(int(val))

    # 💡 Tips
    st.info(emotion_tips[emotion])

    # 🎵 Music
    if emotion in emotion_music:
        st.markdown("### 🎵 Mood Music")
        st.video(emotion_music[emotion])

# =========================
# IMAGE MODE
# =========================

if mode == "Image":

    file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

    if file:

        # Read image properly
        image = Image.open(file).convert("RGB")

        # Convert PIL -> NumPy
        img = np.array(image)

        # Create copies
        rgb = img.copy()
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # Upscale tiny images
        if img.shape[0] < 300 or img.shape[1] < 300:
            img = cv2.resize(
                img,
                None,
                fx=4,
                fy=4,
                interpolation=cv2.INTER_CUBIC
            )

            rgb = img.copy()
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # Face detection
        results = face_detector.process(rgb)

        if results.detections:

            for det in results.detections:

                bbox = det.location_data.relative_bounding_box
                h, w, _ = img.shape

                # Safe coordinates
                x = max(0, int(bbox.xmin * w))
                y = max(0, int(bbox.ymin * h))
                width = int(bbox.width * w)
                height = int(bbox.height * h)

                # Prevent overflow
                width = min(width, w - x)
                height = min(height, h - y)

                # Crop face
                face = gray[y:y+height, x:x+width]

                if face.size == 0:
                    continue

                # Face tracking
                cx, cy = x + width//2, y + height//2
                face_id = get_face_id(cx, cy)

                # Prediction
                emotion, confidence, probs = predict_face(face)
                emoji = emotion_emojis[emotion]

                # Draw box
                cv2.rectangle(
                    img,
                    (x, y),
                    (x + width, y + height),
                    (0, 255, 0),
                    2
                )

                # Label
                cv2.putText(
                    img,
                    f"ID {face_id}: {emoji} {emotion} {confidence:.1f}%",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            st.image(
                img,
                channels="RGB",
                width=700
            )

            # Result
            show_result(emotion, confidence, probs)

        else:

            # Backup detection using OpenCV
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=3
            )

            if len(faces) > 0:

                for (x, y, width, height) in faces:

                    face = gray[y:y+height, x:x+width]

                    if face.size == 0:
                        continue

                    emotion, confidence, probs = predict_face(face)
                    emoji = emotion_emojis[emotion]

                    cv2.rectangle(
                        img,
                        (x, y),
                        (x + width, y + height),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        img,
                        f"{emoji} {emotion} {confidence:.1f}%",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                st.image(
                    img,
                    channels="RGB",
                    width=700
                )

                show_result(emotion, confidence, probs)

            else:
                st.warning("⚠️ No face detected")

# =========================
# WEBCAM + LIVE VIDEO
# =========================
elif mode in ["Webcam", "Live Video"]:

    run = st.checkbox("Start Camera")
    FRAME_WINDOW = st.image([])
    cap = cv2.VideoCapture(0)

    while run and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = face_detector.process(rgb)

        if results.detections:
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                h, w, _ = frame.shape

                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)

                face = gray[y:y+height, x:x+width]
                if face.size == 0:
                    continue

                cx, cy = x + width//2, y + height//2
                face_id = get_face_id(cx, cy)

                emotion, confidence, probs = predict_face(face)
                emoji = emotion_emojis[emotion]

                cv2.rectangle(frame,(x,y),(x+width,y+height),(0,255,0),2)
                cv2.putText(frame,
                            f"ID {face_id}: {emoji} {emotion} {confidence:.1f}%",
                            (x,y-10), cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

        FRAME_WINDOW.image(frame, channels="BGR")

    cap.release()

# =========================
# UPLOAD VIDEO MODE
# =========================
elif mode == "Upload Video":

    st.markdown("### 🎥 Upload Video for Emotion Detection")

    video_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

    if video_file is not None:

        # Save uploaded file temporarily
        tfile = open("temp_video.mp4", "wb")
        tfile.write(video_file.read())

        cap = cv2.VideoCapture("temp_video.mp4")

        FRAME_WINDOW = st.image([])
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Process every 3rd frame (performance boost)
            frame_count += 1
            if frame_count % 3 != 0:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = face_detector.process(rgb)

            if results.detections:
                for det in results.detections:
                    bbox = det.location_data.relative_bounding_box
                    h, w, _ = frame.shape

                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    width = int(bbox.width * w)
                    height = int(bbox.height * h)

                    face = gray[y:y+height, x:x+width]
                    if face.size == 0:
                        continue

                    cx, cy = x + width//2, y + height//2
                    face_id = get_face_id(cx, cy)

                    emotion, confidence, probs = predict_face(face)
                    emoji = emotion_emojis[emotion]

                    cv2.rectangle(frame,(x,y),(x+width,y+height),(0,255,0),2)
                    cv2.putText(frame,
                                f"ID {face_id}: {emoji} {emotion} {confidence:.1f}%",
                                (x,y-10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0,255,0),
                                2)

            FRAME_WINDOW.image(frame, channels="BGR")

        cap.release()
        st.success("✅ Video processing complete")