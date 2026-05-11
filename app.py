import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
from deepface import DeepFace


# --- 1. Custom UI Design (Theming & Styling) ---
st.set_page_config(
    page_title="MindMirror: AI Emotion Detector",
    page_icon="🎭",
    layout="wide",  # Use wider layout for side-by-side components
    initial_sidebar_state="expanded"
)

# Custom CSS to inject the violet gradient background and teal buttons
# --- 1. Custom UI Design (Enhanced Theming & Styling) ---
st.set_page_config(
    page_title="MindMirror: AI Emotion Detector",
    page_icon="🎭",
    layout="wide",  # Use wider layout for side-by-side components
    initial_sidebar_state="expanded"
)

# Function to read image and convert to base64 for background
import base64
def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

# Read and encode background image (optional, if you had a bg.jpg, otherwise just use the advanced gradient below)
# bg_img_base64 = get_base64_of_bin_file("images/bg.jpg")

# Enhanced Custom CSS
st.markdown(f"""
<style>
    /* Enhanced Gradient background for the whole page 
       Uses multiple stops and slightly shifted angles for depth, suggesting dimension.
       You can replace the url part if you have a local image base64 as in previous version, 
       but here's a pure advanced gradient example that creates depth.
    */
    [data-testid="stAppViewContainer"] {{
        background-image: radial-gradient(circle at center, #30185A 0%, #1A0B2E 60%, #000 100%); 
        /* background-image: url("data:image/jpeg;base64,{{bg_img_base64}}"), radial-gradient(circle at center, #30185A 0%, #1A0B2E 70%, #000 100%); /* Example with image and gradient */
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        color: white;
    }}
    
    /* Make the sidebar slightly more distinct yet transparent, blending with gradient but with some depth */
    [data-testid="stSidebar"] {{
        background-color: rgba(10, 5, 20, 0.7); /* Deeper shadow color for sidebar base, more transparent */
        box-shadow: inset -5px 0 10px rgba(0, 0, 0, 0.4); /* Subtle inner shadow for depth separation from main content */
    }}

    /* Customizing headings and all text to remain white and readable, using a sleek font */
    h1, h2, h3, h4, p, span, div, label, li {{
        color: white !important;
        font-family: 'Inter', 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }}

    /* 🎭 ILLUMINATING TITLE EFFECT (for h1 in MindMirror title)
       Layered text shadows create the glow, keeping letter bodies clean and slightly darker.
    */
    .mindmirror-title {{
        text-shadow: 
            0 0 5px #00E5FF, 
            0 0 10px #00E5FF, 
            0 0 20px #00E5FF, 
            0 0 40px #00E5FF, 
            0 0 80px #00E5FF, 
            0 0 120px #00E5FF;
        color: #1A0B2E !important; /* Slightly darker body to contrast with glow, can also keep white with different glow colors */
        padding-bottom: 20px; /* Some spacing below the illuminated title */
    }}

    /* Enhance overall dimensionality of elements with subtle shadows and depth-simulating borders */
    .stAlert, [data-testid="stColumn"] {{
        background-color: rgba(26, 11, 46, 0.4); /* Transparent dark background for elements */
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.05); /* Very subtle light border for definition */
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.5); /* Outer shadow for floating effect and depth */
        margin-bottom: 20px;
        padding: 20px;
    }}

    /* Specifically style column content for better organization with dimension */
    [data-testid="stColumn"] {{
        box-shadow: inset 0 0 10px rgba(0, 0, 0, 0.3); /* Subtle inner shadow within columns for dimension */
    }}

    /* Stylizing expanders (accordions) slightly for depth */
    .streamlit-expanderHeader {{
        color: white !important;
    }}
    .streamlit-expanderContent {{
        background-color: rgba(10, 5, 20, 0.3); /* Slightly transparent background for expanded content */
    }}

    /* Visual Impact for Right Column Content specifically 
       We add a very subtle additional gradient and inner shadow *within* the column itself 
       to create distinct dimensionality and visual impact without breaking theme.
    */
    div[data-testid="stColumn"]:last-child {{
        background-image: radial-gradient(circle at 70% 30%, rgba(48, 24, 90, 0.3) 0%, rgba(26, 11, 46, 0.1) 60%, transparent 100%);
        box-shadow: inset 0 0 15px rgba(0, 0, 0, 0.5); /* Stronger inner shadow for defined separation */
    }}

    /* Restyling info alerts slightly for depth */
    .stAlert {{
        border-color: rgba(0, 229, 255, 0.3); /* Teal tinted border hint */
        background-color: rgba(26, 11, 46, 0.6); /* Slightly darker/more opaque info alert background */
    }}

    /* Enhanced Teal Button Styling - slightly more glow on hover */
    div.stButton > button {{
        background-color: #00E5FF !important; /* Bright Teal */
        color: #1A0B2E !important; /* Dark text for contrast */
        font-weight: bold;
        font-size: 1.2rem;
        padding: 1rem 2.5rem;
        border-radius: 12px;
        border: 1px solid transparent;
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 1px;
    }}

    div.stButton > button:hover {{
        background-color: white !important;
        box-shadow: 0 0 25px 8px rgba(0, 229, 255, 0.6); /* Enhanced hover glow shadow */
        color: #1A0B2E !important;
        border: 1px solid #00E5FF;
    }}
</style>
""", unsafe_allow_html=True)

# Function for background image (can re-add if needed as described above)

# --- 2. Backend Logic (AI Model) ---

# Load the face detector cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# This class processes every frame of the video feed
class EmotionTransformer(VideoTransformerBase):
    def __init__(self):
        self.emotion_text = "Neutral"

    def transform(self, frame):
        # Convert frame to numpy array (BGR)
        img = frame.to_ndarray(format="bgr24")

        # Prepare for face detection (grayscale)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

        for (x, y, w, h) in faces:
            # 1. Draw a teal rectangle around the face
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 229, 255), 2)

            try:
                # 2. Extract and analyze the face using DeepFace
                face_roi = img[y:y + h, x:x + w]
                # enforce_detection=False prevents crashing on quick movements
                results = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
                
                # 3. Get the dominant emotion
                emotion = results[0]['dominant_emotion']
                self.emotion_text = emotion

                # 4. Draw the emotion label above the face
                cv2.putText(img, emotion.upper(), (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 229, 255), 3)

            except Exception as e:
                # If analysis fails on a frame, ignore it and keep the previous emotion
                pass

        return img

# --- 3. Frontend UI Layout (Streamlit Features) ---

# App Header

st.title("🎭 MindMirror: AI Emotion Detector")
st.markdown("---")

# Use columns to split the screen layout
col1, col2 = st.columns([2, 1], gap="large") # Left column wider for the video

with col1:
    st.subheader("Your Real-Time Mirror")
    
    # --- Feature: Camera and Face Icon ---
    # This acts as the "Start Emotion Mirror" button
    st.info("👈 Click **START** to turn on your webcam. Ensure your face is clearly visible.")
    
    # Webrtc Streamer (The Mirror)
    webrtc_streamer(
        key="emotion-mirror", 
        video_transformer_factory=EmotionTransformer,
        # Default button behavior handles start/stop smoothly
    )

with col2:
    st.subheader("Analysis Insights")

    # --- Feature: Status Indicators ---
    st.markdown("#### **Current Detected State:**")
    st.info("The emotion with the highest confidence score will be overlaid in real-time.")
    
    # Placeholder for displaying dynamic status if desired (using webrtc.context is complex, 
    # overlays on video are usually sufficient)
    
    # --- Feature: Model & Performance ---
    with st.expander("AI Model Settings", expanded=True):
        st.write("Using pre-trained DeepFace (VGG-Face) model.")
        performance_mode = st.select_slider(
            "Optimization Mode:",
            options=["Accuracy", "Balanced", "Speed"],
            value="Balanced"
        )
        st.caption("Lowering accuracy can improve frame rate on older CPUs.")

    # --- Feature: Instructions ---
    with st.expander("About & How to Use", expanded=False):
        st.markdown("""
        1. Click the **START** button on the video player.
        2. Give the browser permission to access your webcam.
        3. A blue box will appear around your face.
        4. The AI detects one of 7 emotions: *Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral*.
        """)

# --- 4. Sidebar Controls (Standard Streamlit placement) ---
with st.sidebar:
    st.header("⚙️ App Controls")
    st.markdown("---")
    
    st.subheader("Camera Source")
    camera_id = st.selectbox("Select Webcam Device:", options=[0, 1, 2], index=0)
    st.caption("Change this if your primary camera is not displaying.")

    st.markdown("---")
    st.caption("Developed with Streamlit and DeepFace AI.")