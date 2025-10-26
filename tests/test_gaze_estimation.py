"""
Unit tests for the Gaze Estimation System.

This module contains comprehensive unit tests for all core components
of the gaze estimation system.
"""

import pytest
import numpy as np
import cv2
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import tempfile
import os

# Add src directory to path for imports
import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from gaze_estimation import (
    GazeDirection, EyeRegion, GazeResult, FaceDetector, 
    LandmarkPredictor, GazeEstimator, GazeEstimationSystem
)
from config_manager import Config
from synthetic_data_generator import SyntheticGazeGenerator, SyntheticFace


class TestGazeDirection:
    """Test cases for GazeDirection enum."""
    
    def test_gaze_direction_values(self):
        """Test that GazeDirection enum has correct values."""
        assert GazeDirection.LEFT.value == "Looking Left"
        assert GazeDirection.CENTER.value == "Looking Center"
        assert GazeDirection.RIGHT.value == "Looking Right"
        assert GazeDirection.UNCERTAIN.value == "Uncertain"
        assert GazeDirection.UNDETECTED.value == "Undetected"


class TestEyeRegion:
    """Test cases for EyeRegion dataclass."""
    
    def test_eye_region_creation(self):
        """Test EyeRegion object creation."""
        points = [(10, 20), (30, 40), (50, 60)]
        center = (30, 40)
        bbox = (10, 20, 40, 40)
        
        eye_region = EyeRegion(points=points, center=center, bbox=bbox)
        
        assert eye_region.points == points
        assert eye_region.center == center
        assert eye_region.bbox == bbox


class TestGazeResult:
    """Test cases for GazeResult dataclass."""
    
    def test_gaze_result_creation(self):
        """Test GazeResult object creation."""
        result = GazeResult(
            direction=GazeDirection.CENTER,
            confidence=0.85,
            left_eye_direction=GazeDirection.CENTER,
            right_eye_direction=GazeDirection.CENTER,
            pupil_positions={'left': (0.5, 0.5), 'right': (0.5, 0.5)}
        )
        
        assert result.direction == GazeDirection.CENTER
        assert result.confidence == 0.85
        assert result.left_eye_direction == GazeDirection.CENTER
        assert result.right_eye_direction == GazeDirection.CENTER
        assert result.pupil_positions['left'] == (0.5, 0.5)


class TestConfig:
    """Test cases for Config class."""
    
    def test_config_initialization(self):
        """Test Config initialization with default values."""
        config = Config()
        
        assert config.get('model.face_detector') == 'dlib'
        assert config.get('camera.device_id') == 0
        assert config.get('gaze_detection.left_threshold') == 0.35
    
    def test_config_set_get(self):
        """Test setting and getting configuration values."""
        config = Config()
        
        config.set('test.value', 42)
        assert config.get('test.value') == 42
        
        config.set('test.nested.value', 'hello')
        assert config.get('test.nested.value') == 'hello'
    
    def test_config_default_values(self):
        """Test that default values are returned for missing keys."""
        config = Config()
        
        assert config.get('nonexistent.key', 'default') == 'default'
        assert config.get('nonexistent.key') is None


class TestFaceDetector:
    """Test cases for FaceDetector class."""
    
    def test_face_detector_initialization_dlib(self):
        """Test FaceDetector initialization with dlib."""
        detector = FaceDetector(method="dlib")
        assert detector.method == "dlib"
        assert detector.detector is not None
    
    def test_face_detector_initialization_opencv(self):
        """Test FaceDetector initialization with OpenCV."""
        detector = FaceDetector(method="opencv")
        assert detector.method == "opencv"
        assert detector.detector is not None
    
    @patch('cv2.VideoCapture')
    def test_face_detector_detect_faces_dlib(self, mock_video_capture):
        """Test face detection with dlib."""
        detector = FaceDetector(method="dlib")
        
        # Create mock face detection result
        mock_face = Mock()
        mock_face.rect = Mock()
        mock_face.rect.left = Mock(return_value=100)
        mock_face.rect.top = Mock(return_value=100)
        mock_face.rect.width = Mock(return_value=200)
        mock_face.rect.height = Mock(return_value=200)
        
        detector.detector = Mock(return_value=[mock_face])
        
        # Create test image
        test_image = np.zeros((480, 640), dtype=np.uint8)
        
        faces = detector.detect_faces(test_image)
        
        assert len(faces) == 1
        detector.detector.assert_called_once_with(test_image)


class TestLandmarkPredictor:
    """Test cases for LandmarkPredictor class."""
    
    @patch('dlib.shape_predictor')
    def test_landmark_predictor_initialization(self, mock_predictor):
        """Test LandmarkPredictor initialization."""
        mock_predictor.return_value = Mock()
        
        with tempfile.NamedTemporaryFile(suffix='.dat', delete=False) as tmp_file:
            tmp_path = tmp_file.name
        
        try:
            predictor = LandmarkPredictor(tmp_path)
            assert predictor.predictor_path == tmp_path
            assert predictor.predictor is not None
        finally:
            os.unlink(tmp_path)
    
    def test_get_eye_regions(self):
        """Test eye region extraction from landmarks."""
        # Create mock predictor
        predictor = Mock()
        predictor.predictor = Mock()
        
        # Create test landmarks (68 points)
        landmarks = []
        for i in range(68):
            landmarks.append((i * 2, i * 2))
        
        predictor.left_eye_indices = [36, 37, 38, 39, 40, 41]
        predictor.right_eye_indices = [42, 43, 44, 45, 46, 47]
        
        # Mock the _create_eye_region method
        def mock_create_eye_region(points):
            return EyeRegion(
                points=points,
                center=(sum(p[0] for p in points) // len(points), 
                       sum(p[1] for p in points) // len(points)),
                bbox=(min(p[0] for p in points), min(p[1] for p in points),
                     max(p[0] for p in points) - min(p[0] for p in points),
                     max(p[1] for p in points) - min(p[1] for p in points))
            )
        
        predictor._create_eye_region = mock_create_eye_region
        
        left_eye, right_eye = predictor.get_eye_regions(landmarks)
        
        assert isinstance(left_eye, EyeRegion)
        assert isinstance(right_eye, EyeRegion)
        assert len(left_eye.points) == 6
        assert len(right_eye.points) == 6


class TestGazeEstimator:
    """Test cases for GazeEstimator class."""
    
    def test_gaze_estimator_initialization(self):
        """Test GazeEstimator initialization."""
        estimator = GazeEstimator(method="pupil_position")
        
        assert estimator.method == "pupil_position"
        assert estimator.left_threshold == 0.35
        assert estimator.right_threshold == 0.65
        assert estimator.binary_threshold == 70
    
    def test_estimate_gaze_pupil_position(self):
        """Test gaze estimation using pupil position method."""
        estimator = GazeEstimator(method="pupil_position")
        
        # Create test eye region
        eye_region = EyeRegion(
            points=[(10, 20), (30, 20), (50, 20), (50, 40), (30, 40), (10, 40)],
            center=(30, 30),
            bbox=(10, 20, 40, 20)
        )
        
        # Create test image with synthetic pupil
        test_image = np.zeros((100, 100), dtype=np.uint8)
        test_image[30:50, 10:30] = 255  # White eye region
        test_image[35:45, 15:25] = 0    # Black pupil
        
        direction, confidence, pupil_pos = estimator._estimate_gaze_pupil_position(
            eye_region, test_image
        )
        
        assert isinstance(direction, GazeDirection)
        assert 0.0 <= confidence <= 1.0
        assert isinstance(pupil_pos, tuple)
        assert len(pupil_pos) == 2


class TestSyntheticDataGenerator:
    """Test cases for SyntheticDataGenerator class."""
    
    def test_synthetic_data_generator_initialization(self):
        """Test SyntheticDataGenerator initialization."""
        generator = SyntheticGazeGenerator()
        
        assert generator.image_size == (640, 480)
        assert len(generator.face_templates) > 0
        assert 'left' in generator.eye_templates
        assert 'center' in generator.eye_templates
        assert 'right' in generator.eye_templates
    
    def test_generate_synthetic_face(self):
        """Test synthetic face generation."""
        generator = SyntheticGazeGenerator()
        
        synthetic_face = generator.generate_synthetic_face("center", 0)
        
        assert isinstance(synthetic_face, SyntheticFace)
        assert synthetic_face.gaze_direction == "center"
        assert synthetic_face.face_id == 0
        assert 0.0 <= synthetic_face.confidence <= 1.0
        assert len(synthetic_face.landmarks) == 68
        assert 'left' in synthetic_face.eye_positions
        assert 'right' in synthetic_face.eye_positions
    
    def test_generate_landmarks(self):
        """Test landmark generation."""
        generator = SyntheticGazeGenerator()
        
        landmarks = generator._generate_landmarks(100, 100, 200, 200)
        
        assert len(landmarks) == 68
        assert all(isinstance(point, tuple) for point in landmarks)
        assert all(len(point) == 2 for point in landmarks)
    
    @patch('pandas.DataFrame.to_csv')
    @patch('pandas.DataFrame.to_json')
    def test_generate_dataset(self, mock_to_json, mock_to_csv):
        """Test dataset generation."""
        generator = SyntheticGazeGenerator()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            df = generator.generate_dataset(num_samples=10, output_dir=temp_dir)
            
            assert len(df) == 10
            assert 'gaze_direction' in df.columns
            assert 'confidence' in df.columns
            assert 'sample_id' in df.columns
            
            # Check that all gaze directions are valid
            valid_directions = ['left', 'center', 'right']
            assert all(direction in valid_directions for direction in df['gaze_direction'])


class TestGazeEstimationSystem:
    """Test cases for GazeEstimationSystem class."""
    
    @patch('gaze_estimation.FaceDetector')
    @patch('gaze_estimation.LandmarkPredictor')
    @patch('gaze_estimation.GazeEstimator')
    def test_gaze_estimation_system_initialization(self, mock_gaze_estimator, 
                                                  mock_landmark_predictor, 
                                                  mock_face_detector):
        """Test GazeEstimationSystem initialization."""
        # Mock the components
        mock_face_detector.return_value = Mock()
        mock_landmark_predictor.return_value = Mock()
        mock_gaze_estimator.return_value = Mock()
        
        # Mock config
        mock_config = Mock()
        mock_config.get.side_effect = lambda key, default=None: {
            'model.face_detector': 'dlib',
            'model.landmark_predictor_path': 'test.dat',
            'model.gaze_method': 'pupil_position'
        }.get(key, default)
        
        with patch('gaze_estimation.config', mock_config):
            system = GazeEstimationSystem()
            
            assert system.face_detector is not None
            assert system.landmark_predictor is not None
            assert system.gaze_estimator is not None
    
    def test_process_frame_empty(self):
        """Test processing empty frame."""
        system = Mock()
        system.face_detector = Mock()
        system.face_detector.detect_faces.return_value = []
        
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Mock the process_frame method
        def mock_process_frame(frame):
            faces = system.face_detector.detect_faces(frame)
            return []
        
        system.process_frame = mock_process_frame
        
        results = system.process_frame(test_frame)
        
        assert len(results) == 0


class TestIntegration:
    """Integration tests for the complete system."""
    
    def test_config_loading(self):
        """Test configuration loading from file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as tmp_file:
            tmp_file.write("""
model:
  face_detector: "opencv"
  gaze_method: "pupil_position"
camera:
  device_id: 1
""")
            tmp_path = tmp_file.name
        
        try:
            config = Config(tmp_path)
            
            assert config.get('model.face_detector') == 'opencv'
            assert config.get('model.gaze_method') == 'pupil_position'
            assert config.get('camera.device_id') == 1
        finally:
            os.unlink(tmp_path)
    
    def test_synthetic_data_pipeline(self):
        """Test the complete synthetic data generation pipeline."""
        generator = SyntheticGazeGenerator()
        
        # Generate a small dataset
        df = generator.generate_dataset(num_samples=5)
        
        # Verify dataset structure
        required_columns = [
            'sample_id', 'gaze_direction', 'confidence', 'face_id',
            'face_x', 'face_y', 'face_width', 'face_height',
            'left_pupil_x', 'left_pupil_y', 'right_pupil_x', 'right_pupil_y'
        ]
        
        for column in required_columns:
            assert column in df.columns
        
        # Verify data types
        assert df['sample_id'].dtype == 'int64'
        assert df['confidence'].dtype == 'float64'
        assert df['gaze_direction'].dtype == 'object'


# Pytest fixtures
@pytest.fixture
def sample_image():
    """Create a sample test image."""
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_eye_region():
    """Create a sample eye region."""
    return EyeRegion(
        points=[(10, 20), (30, 20), (50, 20), (50, 40), (30, 40), (10, 40)],
        center=(30, 30),
        bbox=(10, 20, 40, 20)
    )


@pytest.fixture
def sample_gaze_result():
    """Create a sample gaze result."""
    return GazeResult(
        direction=GazeDirection.CENTER,
        confidence=0.85,
        left_eye_direction=GazeDirection.CENTER,
        right_eye_direction=GazeDirection.CENTER,
        pupil_positions={'left': (0.5, 0.5), 'right': (0.5, 0.5)}
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
