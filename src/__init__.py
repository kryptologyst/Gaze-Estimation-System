"""
Gaze Estimation System - A modern computer vision system for gaze direction estimation.

This package provides comprehensive gaze estimation capabilities including:
- Real-time gaze direction detection
- Multiple detection methods (dlib, OpenCV, MediaPipe)
- Advanced analytics and visualization
- Web interface and CLI tools
- Synthetic data generation for testing
"""

__version__ = "1.0.0"
__author__ = "Gaze Estimation Team"
__email__ = "contact@gaze-estimation.com"

from .gaze_estimation import (
    GazeDirection,
    EyeRegion,
    GazeResult,
    FaceDetector,
    LandmarkPredictor,
    GazeEstimator,
    GazeEstimationSystem
)

from .config_manager import Config

from .synthetic_data_generator import (
    SyntheticFace,
    SyntheticGazeGenerator
)

from .advanced_gaze_estimation import (
    GazeVector,
    EyeRegionCNN,
    AttentionGazeEstimator,
    EnsembleGazeEstimator,
    AdvancedGazeEstimator
)

__all__ = [
    # Core classes
    'GazeDirection',
    'EyeRegion', 
    'GazeResult',
    'FaceDetector',
    'LandmarkPredictor',
    'GazeEstimator',
    'GazeEstimationSystem',
    
    # Configuration
    'Config',
    
    # Synthetic data
    'SyntheticFace',
    'SyntheticGazeGenerator',
    
    # Advanced methods
    'GazeVector',
    'EyeRegionCNN',
    'AttentionGazeEstimator',
    'EnsembleGazeEstimator',
    'AdvancedGazeEstimator',
]
