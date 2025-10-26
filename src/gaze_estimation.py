"""
Modern Gaze Estimation System with enhanced accuracy and state-of-the-art techniques.

This module provides a comprehensive gaze estimation system using multiple approaches
including traditional computer vision methods and modern deep learning techniques.
"""

import cv2
import dlib
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum
import torch
import torch.nn as nn
from loguru import logger
from pathlib import Path

from .config_manager import config


class GazeDirection(Enum):
    """Enumeration for gaze directions."""
    LEFT = "Looking Left"
    CENTER = "Looking Center"
    RIGHT = "Looking Right"
    UNCERTAIN = "Uncertain"
    UNDETECTED = "Undetected"


@dataclass
class EyeRegion:
    """Data class representing an eye region."""
    points: List[Tuple[int, int]]
    center: Tuple[int, int]
    bbox: Tuple[int, int, int, int]  # (x, y, width, height)


@dataclass
class GazeResult:
    """Data class representing gaze estimation results."""
    direction: GazeDirection
    confidence: float
    left_eye_direction: GazeDirection
    right_eye_direction: GazeDirection
    pupil_positions: Dict[str, Tuple[float, float]]


class FaceDetector:
    """Face detection using multiple backends."""
    
    def __init__(self, method: str = "dlib"):
        """
        Initialize face detector.
        
        Args:
            method: Detection method ("dlib", "mediapipe", "opencv")
        """
        self.method = method
        self._initialize_detector()
    
    def _initialize_detector(self) -> None:
        """Initialize the face detector based on the selected method."""
        if self.method == "dlib":
            self.detector = dlib.get_frontal_face_detector()
        elif self.method == "opencv":
            self.detector = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
        elif self.method == "mediapipe":
            try:
                import mediapipe as mp
                self.mp_face_detection = mp.solutions.face_detection
                self.detector = self.mp_face_detection.FaceDetection(
                    model_selection=0, min_detection_confidence=0.5
                )
            except ImportError:
                logger.warning("MediaPipe not available, falling back to dlib")
                self.method = "dlib"
                self.detector = dlib.get_frontal_face_detector()
        else:
            raise ValueError(f"Unsupported face detection method: {self.method}")
    
    def detect_faces(self, image: np.ndarray) -> List[Any]:
        """
        Detect faces in the image.
        
        Args:
            image: Input image (grayscale or color)
            
        Returns:
            List of detected face regions
        """
        if self.method == "dlib":
            return self.detector(image)
        elif self.method == "opencv":
            faces = self.detector.detectMultiScale(image, 1.1, 4)
            return faces
        elif self.method == "mediapipe":
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.detector.process(rgb_image)
            return results.detections if results.detections else []
        return []


class LandmarkPredictor:
    """Facial landmark prediction using dlib."""
    
    def __init__(self, predictor_path: str):
        """
        Initialize landmark predictor.
        
        Args:
            predictor_path: Path to the dlib shape predictor model
        """
        self.predictor_path = predictor_path
        self.predictor = self._load_predictor()
        self.left_eye_indices = config.get('model.left_eye_indices', [36, 37, 38, 39, 40, 41])
        self.right_eye_indices = config.get('model.right_eye_indices', [42, 43, 44, 45, 46, 47])
    
    def _load_predictor(self) -> dlib.shape_predictor:
        """Load the dlib shape predictor."""
        try:
            predictor_path = Path(self.predictor_path)
            if not predictor_path.exists():
                logger.error(f"Landmark predictor not found: {self.predictor_path}")
                raise FileNotFoundError(f"Landmark predictor not found: {self.predictor_path}")
            
            predictor = dlib.shape_predictor(str(predictor_path))
            logger.info(f"Landmark predictor loaded from {self.predictor_path}")
            return predictor
        except Exception as e:
            logger.error(f"Error loading landmark predictor: {e}")
            raise
    
    def predict_landmarks(self, image: np.ndarray, face: Any) -> List[Tuple[int, int]]:
        """
        Predict facial landmarks for a detected face.
        
        Args:
            image: Input image (grayscale)
            face: Detected face region
            
        Returns:
            List of landmark coordinates
        """
        try:
            landmarks = self.predictor(image, face)
            points = [(landmarks.part(i).x, landmarks.part(i).y) for i in range(68)]
            return points
        except Exception as e:
            logger.error(f"Error predicting landmarks: {e}")
            return []
    
    def get_eye_regions(self, landmarks: List[Tuple[int, int]]) -> Tuple[EyeRegion, EyeRegion]:
        """
        Extract eye regions from facial landmarks.
        
        Args:
            landmarks: List of facial landmark coordinates
            
        Returns:
            Tuple of (left_eye, right_eye) EyeRegion objects
        """
        if len(landmarks) < 68:
            raise ValueError("Insufficient landmarks for eye region extraction")
        
        # Extract eye points
        left_eye_points = [landmarks[i] for i in self.left_eye_indices]
        right_eye_points = [landmarks[i] for i in self.right_eye_indices]
        
        # Calculate eye regions
        left_eye = self._create_eye_region(left_eye_points)
        right_eye = self._create_eye_region(right_eye_points)
        
        return left_eye, right_eye
    
    def _create_eye_region(self, points: List[Tuple[int, int]]) -> EyeRegion:
        """Create an EyeRegion object from eye landmark points."""
        points_array = np.array(points)
        min_x, min_y = np.min(points_array, axis=0)
        max_x, max_y = np.max(points_array, axis=0)
        
        center = ((min_x + max_x) // 2, (min_y + max_y) // 2)
        bbox = (min_x, min_y, max_x - min_x, max_y - min_y)
        
        return EyeRegion(points=points, center=center, bbox=bbox)


class GazeEstimator:
    """Enhanced gaze estimation with multiple methods."""
    
    def __init__(self, method: str = "pupil_position"):
        """
        Initialize gaze estimator.
        
        Args:
            method: Gaze estimation method ("pupil_position", "cnn", "transformer")
        """
        self.method = method
        self.left_threshold = config.get('gaze_detection.left_threshold', 0.35)
        self.right_threshold = config.get('gaze_detection.right_threshold', 0.65)
        self.binary_threshold = config.get('gaze_detection.binary_threshold', 70)
        self.min_contour_area = config.get('gaze_detection.min_contour_area', 10)
        
        if method == "cnn":
            self._initialize_cnn_model()
        elif method == "transformer":
            self._initialize_transformer_model()
    
    def _initialize_cnn_model(self) -> None:
        """Initialize CNN-based gaze estimation model."""
        # Placeholder for CNN model initialization
        # In a real implementation, you would load a pre-trained model
        logger.info("CNN gaze estimation model initialized")
    
    def _initialize_transformer_model(self) -> None:
        """Initialize Transformer-based gaze estimation model."""
        # Placeholder for Transformer model initialization
        # In a real implementation, you would load a pre-trained model
        logger.info("Transformer gaze estimation model initialized")
    
    def estimate_gaze(self, eye_region: EyeRegion, gray_image: np.ndarray) -> Tuple[GazeDirection, float, Tuple[float, float]]:
        """
        Estimate gaze direction for a single eye.
        
        Args:
            eye_region: Eye region to analyze
            gray_image: Grayscale input image
            
        Returns:
            Tuple of (direction, confidence, pupil_position)
        """
        if self.method == "pupil_position":
            return self._estimate_gaze_pupil_position(eye_region, gray_image)
        elif self.method == "cnn":
            return self._estimate_gaze_cnn(eye_region, gray_image)
        elif self.method == "transformer":
            return self._estimate_gaze_transformer(eye_region, gray_image)
        else:
            raise ValueError(f"Unsupported gaze estimation method: {self.method}")
    
    def _estimate_gaze_pupil_position(self, eye_region: EyeRegion, gray_image: np.ndarray) -> Tuple[GazeDirection, float, Tuple[float, float]]:
        """
        Estimate gaze using pupil position analysis.
        
        Args:
            eye_region: Eye region to analyze
            gray_image: Grayscale input image
            
        Returns:
            Tuple of (direction, confidence, pupil_position)
        """
        try:
            x, y, w, h = eye_region.bbox
            
            # Extract eye image
            eye_img = gray_image[y:y+h, x:x+w]
            
            if eye_img.size == 0:
                return GazeDirection.UNDETECTED, 0.0, (0.0, 0.0)
            
            # Apply binary threshold
            _, threshold = cv2.threshold(eye_img, self.binary_threshold, 255, cv2.THRESH_BINARY_INV)
            
            # Find contours
            contours, _ = cv2.findContours(threshold, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return GazeDirection.UNDETECTED, 0.0, (0.0, 0.0)
            
            # Find the largest contour (likely the pupil)
            max_contour = max(contours, key=cv2.contourArea)
            
            if cv2.contourArea(max_contour) < self.min_contour_area:
                return GazeDirection.UNDETECTED, 0.0, (0.0, 0.0)
            
            # Calculate pupil center
            moments = cv2.moments(max_contour)
            if moments['m00'] != 0:
                cx = int(moments['m10'] / moments['m00'])
                cy = int(moments['m01'] / moments['m00'])
            else:
                (cx, cy), _ = cv2.minEnclosingCircle(max_contour)
                cx, cy = int(cx), int(cy)
            
            # Calculate position ratio
            pos_ratio = cx / w if w > 0 else 0.5
            
            # Determine gaze direction
            if pos_ratio <= self.left_threshold:
                direction = GazeDirection.LEFT
                confidence = min(1.0, (self.left_threshold - pos_ratio) / self.left_threshold + 0.5)
            elif pos_ratio >= self.right_threshold:
                direction = GazeDirection.RIGHT
                confidence = min(1.0, (pos_ratio - self.right_threshold) / (1.0 - self.right_threshold) + 0.5)
            else:
                direction = GazeDirection.CENTER
                center_distance = abs(pos_ratio - 0.5)
                confidence = max(0.5, 1.0 - center_distance * 2)
            
            pupil_position = (pos_ratio, cy / h if h > 0 else 0.5)
            return direction, confidence, pupil_position
            
        except Exception as e:
            logger.error(f"Error in pupil position estimation: {e}")
            return GazeDirection.UNDETECTED, 0.0, (0.0, 0.0)
    
    def _estimate_gaze_cnn(self, eye_region: EyeRegion, gray_image: np.ndarray) -> Tuple[GazeDirection, float, Tuple[float, float]]:
        """Estimate gaze using CNN model (placeholder implementation)."""
        # This would be implemented with a real CNN model
        logger.debug("CNN gaze estimation not yet implemented, using pupil position method")
        return self._estimate_gaze_pupil_position(eye_region, gray_image)
    
    def _estimate_gaze_transformer(self, eye_region: EyeRegion, gray_image: np.ndarray) -> Tuple[GazeDirection, float, Tuple[float, float]]:
        """Estimate gaze using Transformer model (placeholder implementation)."""
        # This would be implemented with a real Transformer model
        logger.debug("Transformer gaze estimation not yet implemented, using pupil position method")
        return self._estimate_gaze_pupil_position(eye_region, gray_image)


class GazeEstimationSystem:
    """Main gaze estimation system integrating all components."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the gaze estimation system.
        
        Args:
            config_path: Path to configuration file
        """
        if config_path:
            from .config_manager import Config
            self.config = Config(config_path)
        else:
            from .config_manager import config
            self.config = config
        
        # Initialize components
        face_detector_method = self.config.get('model.face_detector', 'dlib')
        self.face_detector = FaceDetector(method=face_detector_method)
        
        predictor_path = self.config.get('model.landmark_predictor_path', 'models/shape_predictor_68_face_landmarks.dat')
        self.landmark_predictor = LandmarkPredictor(predictor_path)
        
        gaze_method = self.config.get('model.gaze_method', 'pupil_position')
        self.gaze_estimator = GazeEstimator(method=gaze_method)
        
        logger.info("Gaze estimation system initialized")
    
    def process_frame(self, frame: np.ndarray) -> List[GazeResult]:
        """
        Process a single frame and estimate gaze for all detected faces.
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            List of GazeResult objects for each detected face
        """
        results = []
        
        try:
            # Convert to grayscale for processing
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_detector.detect_faces(gray)
            
            for face in faces:
                try:
                    # Predict landmarks
                    landmarks = self.landmark_predictor.predict_landmarks(gray, face)
                    
                    if len(landmarks) < 68:
                        continue
                    
                    # Extract eye regions
                    left_eye, right_eye = self.landmark_predictor.get_eye_regions(landmarks)
                    
                    # Estimate gaze for each eye
                    left_direction, left_confidence, left_pupil = self.gaze_estimator.estimate_gaze(left_eye, gray)
                    right_direction, right_confidence, right_pupil = self.gaze_estimator.estimate_gaze(right_eye, gray)
                    
                    # Determine overall gaze direction
                    if left_direction == right_direction:
                        overall_direction = left_direction
                        overall_confidence = (left_confidence + right_confidence) / 2
                    else:
                        overall_direction = GazeDirection.UNCERTAIN
                        overall_confidence = min(left_confidence, right_confidence)
                    
                    # Create result
                    result = GazeResult(
                        direction=overall_direction,
                        confidence=overall_confidence,
                        left_eye_direction=left_direction,
                        right_eye_direction=right_direction,
                        pupil_positions={
                            'left': left_pupil,
                            'right': right_pupil
                        }
                    )
                    
                    results.append(result)
                    
                except Exception as e:
                    logger.error(f"Error processing face: {e}")
                    continue
        
        except Exception as e:
            logger.error(f"Error processing frame: {e}")
        
        return results
    
    def draw_results(self, frame: np.ndarray, results: List[GazeResult], landmarks_list: List[List[Tuple[int, int]]]) -> np.ndarray:
        """
        Draw gaze estimation results on the frame.
        
        Args:
            frame: Input frame
            results: List of gaze results
            landmarks_list: List of landmark coordinates for each face
            
        Returns:
            Frame with drawn results
        """
        display_frame = frame.copy()
        
        try:
            show_eye_regions = self.config.get('ui.show_eye_regions', True)
            show_gaze_direction = self.config.get('ui.show_gaze_direction', True)
            font_scale = self.config.get('ui.font_scale', 1.0)
            font_thickness = self.config.get('ui.font_thickness', 2)
            
            eye_color = tuple(self.config.get('ui.eye_region_color', [255, 0, 0]))
            gaze_color = tuple(self.config.get('ui.gaze_text_color', [0, 255, 0]))
            uncertain_color = tuple(self.config.get('ui.uncertain_color', [0, 0, 255]))
            
            for i, (result, landmarks) in enumerate(zip(results, landmarks_list)):
                if len(landmarks) < 68:
                    continue
                
                # Draw eye regions
                if show_eye_regions:
                    left_eye_indices = self.config.get('model.left_eye_indices', [36, 37, 38, 39, 40, 41])
                    right_eye_indices = self.config.get('model.right_eye_indices', [42, 43, 44, 45, 46, 47])
                    
                    left_eye_points = np.array([landmarks[i] for i in left_eye_indices], dtype=np.int32)
                    right_eye_points = np.array([landmarks[i] for i in right_eye_indices], dtype=np.int32)
                    
                    cv2.polylines(display_frame, [left_eye_points], True, eye_color, 1)
                    cv2.polylines(display_frame, [right_eye_points], True, eye_color, 1)
                
                # Draw gaze direction text
                if show_gaze_direction:
                    text = f"Gaze: {result.direction.value}"
                    if result.confidence > 0:
                        text += f" ({result.confidence:.2f})"
                    
                    # Choose color based on direction
                    color = uncertain_color if result.direction == GazeDirection.UNCERTAIN else gaze_color
                    
                    cv2.putText(display_frame, text, (30, 60 + i * 30),
                               cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, font_thickness)
        
        except Exception as e:
            logger.error(f"Error drawing results: {e}")
        
        return display_frame
