"""
Streamlit Web Interface for Gaze Estimation System.

This module provides a modern web interface for the gaze estimation system
with real-time camera feed, configuration options, and visualization features.
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import List, Dict, Any
import time
from pathlib import Path
import sys

# Add src directory to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from gaze_estimation import GazeEstimationSystem, GazeResult, GazeDirection
from config_manager import Config


class GazeEstimationApp:
    """Main Streamlit application class."""
    
    def __init__(self):
        """Initialize the application."""
        self.gaze_system = None
        self.config = None
        self.session_state = st.session_state
        
        # Initialize session state
        if 'gaze_results' not in self.session_state:
            self.session_state.gaze_results = []
        if 'frame_count' not in self.session_state:
            self.session_state.frame_count = 0
        if 'start_time' not in self.session_state:
            self.session_state.start_time = time.time()
    
    def setup_page(self) -> None:
        """Setup the Streamlit page configuration."""
        st.set_page_config(
            page_title="Gaze Estimation System",
            page_icon="👁️",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        st.title("👁️ Gaze Estimation System")
        st.markdown("Real-time gaze direction estimation using computer vision")
    
    def initialize_system(self) -> bool:
        """Initialize the gaze estimation system."""
        try:
            if self.gaze_system is None:
                with st.spinner("Initializing gaze estimation system..."):
                    self.gaze_system = GazeEstimationSystem()
                    self.config = self.gaze_system.config
                st.success("System initialized successfully!")
                return True
        except Exception as e:
            st.error(f"Failed to initialize system: {e}")
            return False
        return True
    
    def render_sidebar(self) -> None:
        """Render the sidebar with configuration options."""
        st.sidebar.header("⚙️ Configuration")
        
        # Model settings
        st.sidebar.subheader("Model Settings")
        face_detector = st.sidebar.selectbox(
            "Face Detector",
            ["dlib", "opencv", "mediapipe"],
            index=0
        )
        
        gaze_method = st.sidebar.selectbox(
            "Gaze Method",
            ["pupil_position", "cnn", "transformer"],
            index=0
        )
        
        # Detection parameters
        st.sidebar.subheader("Detection Parameters")
        left_threshold = st.sidebar.slider(
            "Left Threshold",
            min_value=0.1,
            max_value=0.5,
            value=0.35,
            step=0.05
        )
        
        right_threshold = st.sidebar.slider(
            "Right Threshold",
            min_value=0.5,
            max_value=0.9,
            value=0.65,
            step=0.05
        )
        
        binary_threshold = st.sidebar.slider(
            "Binary Threshold",
            min_value=30,
            max_value=150,
            value=70,
            step=10
        )
        
        # UI settings
        st.sidebar.subheader("Display Settings")
        show_eye_regions = st.sidebar.checkbox("Show Eye Regions", value=True)
        show_gaze_direction = st.sidebar.checkbox("Show Gaze Direction", value=True)
        
        # Update configuration
        if self.config:
            self.config.set('model.face_detector', face_detector)
            self.config.set('model.gaze_method', gaze_method)
            self.config.set('gaze_detection.left_threshold', left_threshold)
            self.config.set('gaze_detection.right_threshold', right_threshold)
            self.config.set('gaze_detection.binary_threshold', binary_threshold)
            self.config.set('ui.show_eye_regions', show_eye_regions)
            self.config.set('ui.show_gaze_direction', show_gaze_direction)
    
    def render_camera_feed(self) -> None:
        """Render the camera feed and gaze estimation."""
        st.header("📹 Live Camera Feed")
        
        # Camera selection
        col1, col2 = st.columns([3, 1])
        
        with col1:
            camera_id = st.selectbox(
                "Select Camera",
                options=[0, 1, 2],
                index=0,
                help="Select the camera device ID"
            )
        
        with col2:
            if st.button("🔄 Refresh Camera"):
                st.rerun()
        
        # Camera feed placeholder
        camera_placeholder = st.empty()
        
        # Start camera
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            st.error("Could not open camera. Please check your camera connection.")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Process frames
        while True:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to read from camera")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Process frame for gaze estimation
            if self.gaze_system:
                try:
                    # Get landmarks for drawing
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = self.gaze_system.face_detector.detect_faces(gray)
                    landmarks_list = []
                    
                    for face in faces:
                        landmarks = self.gaze_system.landmark_predictor.predict_landmarks(gray, face)
                        if len(landmarks) >= 68:
                            landmarks_list.append(landmarks)
                    
                    # Process gaze estimation
                    results = self.gaze_system.process_frame(frame)
                    
                    # Draw results
                    display_frame = self.gaze_system.draw_results(frame, results, landmarks_list)
                    
                    # Store results for analysis
                    if results:
                        self.session_state.gaze_results.extend(results)
                    
                    # Display frame
                    camera_placeholder.image(display_frame, channels="BGR", use_column_width=True)
                    
                    # Update frame count
                    self.session_state.frame_count += 1
                    
                except Exception as e:
                    st.error(f"Error processing frame: {e}")
                    camera_placeholder.image(frame, channels="BGR", use_column_width=True)
            else:
                camera_placeholder.image(frame, channels="BGR", use_column_width=True)
            
            # Break if stop button is pressed
            if st.button("⏹️ Stop Camera", key="stop_camera"):
                break
        
        cap.release()
    
    def render_analytics(self) -> None:
        """Render analytics and statistics."""
        st.header("📊 Analytics")
        
        if not self.session_state.gaze_results:
            st.info("No gaze data available yet. Start the camera to begin collecting data.")
            return
        
        # Convert results to DataFrame
        data = []
        for result in self.session_state.gaze_results:
            data.append({
                'direction': result.direction.value,
                'confidence': result.confidence,
                'left_eye': result.left_eye_direction.value,
                'right_eye': result.right_eye_direction.value,
                'timestamp': time.time()
            })
        
        df = pd.DataFrame(data)
        
        # Statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Samples", len(df))
        
        with col2:
            avg_confidence = df['confidence'].mean()
            st.metric("Avg Confidence", f"{avg_confidence:.2f}")
        
        with col3:
            runtime = time.time() - self.session_state.start_time
            st.metric("Runtime (s)", f"{runtime:.1f}")
        
        with col4:
            fps = self.session_state.frame_count / runtime if runtime > 0 else 0
            st.metric("FPS", f"{fps:.1f}")
        
        # Direction distribution
        st.subheader("Gaze Direction Distribution")
        direction_counts = df['direction'].value_counts()
        
        fig_pie = px.pie(
            values=direction_counts.values,
            names=direction_counts.index,
            title="Gaze Direction Distribution"
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        
        # Confidence over time
        st.subheader("Confidence Over Time")
        df['time_index'] = range(len(df))
        
        fig_line = px.line(
            df,
            x='time_index',
            y='confidence',
            title="Confidence Over Time",
            labels={'time_index': 'Sample Index', 'confidence': 'Confidence Score'}
        )
        st.plotly_chart(fig_line, use_container_width=True)
        
        # Direction timeline
        st.subheader("Gaze Direction Timeline")
        direction_mapping = {
            'Looking Left': 0,
            'Looking Center': 1,
            'Looking Right': 2,
            'Uncertain': 3,
            'Undetected': 4
        }
        
        df['direction_numeric'] = df['direction'].map(direction_mapping)
        
        fig_timeline = px.scatter(
            df,
            x='time_index',
            y='direction_numeric',
            color='direction',
            title="Gaze Direction Timeline",
            labels={'time_index': 'Sample Index', 'direction_numeric': 'Direction'}
        )
        fig_timeline.update_yaxis(
            tickmode='array',
            tickvals=list(direction_mapping.values()),
            ticktext=list(direction_mapping.keys())
        )
        st.plotly_chart(fig_timeline, use_container_width=True)
    
    def render_export_section(self) -> None:
        """Render data export section."""
        st.header("💾 Export Data")
        
        if not self.session_state.gaze_results:
            st.info("No data to export. Start the camera to collect gaze data.")
            return
        
        # Convert results to exportable format
        export_data = []
        for i, result in enumerate(self.session_state.gaze_results):
            export_data.append({
                'sample_id': i,
                'direction': result.direction.value,
                'confidence': result.confidence,
                'left_eye_direction': result.left_eye_direction.value,
                'right_eye_direction': result.right_eye_direction.value,
                'left_pupil_x': result.pupil_positions['left'][0],
                'left_pupil_y': result.pupil_positions['left'][1],
                'right_pupil_x': result.pupil_positions['right'][0],
                'right_pupil_y': result.pupil_positions['right'][1]
            })
        
        df_export = pd.DataFrame(export_data)
        
        # Export options
        col1, col2 = st.columns(2)
        
        with col1:
            # CSV export
            csv = df_export.to_csv(index=False)
            st.download_button(
                label="📄 Download CSV",
                data=csv,
                file_name=f"gaze_data_{int(time.time())}.csv",
                mime="text/csv"
            )
        
        with col2:
            # JSON export
            json_data = df_export.to_json(orient='records', indent=2)
            st.download_button(
                label="📋 Download JSON",
                data=json_data,
                file_name=f"gaze_data_{int(time.time())}.json",
                mime="application/json"
            )
        
        # Clear data button
        if st.button("🗑️ Clear All Data"):
            self.session_state.gaze_results = []
            self.session_state.frame_count = 0
            self.session_state.start_time = time.time()
            st.success("Data cleared successfully!")
            st.rerun()
    
    def run(self) -> None:
        """Run the main application."""
        self.setup_page()
        
        # Initialize system
        if not self.initialize_system():
            st.stop()
        
        # Create tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📹 Camera", "📊 Analytics", "💾 Export", "ℹ️ About"])
        
        with tab1:
            self.render_sidebar()
            self.render_camera_feed()
        
        with tab2:
            self.render_analytics()
        
        with tab3:
            self.render_export_section()
        
        with tab4:
            self.render_about_section()
    
    def render_about_section(self) -> None:
        """Render the about section."""
        st.header("ℹ️ About")
        
        st.markdown("""
        ## Gaze Estimation System
        
        This application provides real-time gaze direction estimation using computer vision techniques.
        
        ### Features:
        - **Real-time Processing**: Live camera feed with instant gaze estimation
        - **Multiple Detection Methods**: Support for dlib, OpenCV, and MediaPipe face detection
        - **Advanced Analytics**: Comprehensive statistics and visualizations
        - **Data Export**: Export gaze data in CSV and JSON formats
        - **Configurable Parameters**: Adjustable thresholds and settings
        
        ### Technical Details:
        - **Face Detection**: Uses dlib's HOG-based face detector
        - **Landmark Detection**: 68-point facial landmark detection
        - **Gaze Estimation**: Pupil position analysis within eye regions
        - **Confidence Scoring**: Provides confidence metrics for each estimation
        
        ### Use Cases:
        - Attention tracking systems
        - Eye-controlled interfaces
        - Driver alert systems
        - Psychological studies
        - Accessibility applications
        
        ### Requirements:
        - Webcam or camera device
        - dlib shape predictor model file
        - Python 3.8+ with required dependencies
        """)


def main():
    """Main function to run the Streamlit app."""
    app = GazeEstimationApp()
    app.run()


if __name__ == "__main__":
    main()
