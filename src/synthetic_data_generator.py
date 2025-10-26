"""
Synthetic Dataset Generator for Gaze Estimation System.

This module generates synthetic gaze data for testing and demonstration purposes
when real camera data is not available.
"""

import numpy as np
import cv2
import pandas as pd
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass
from pathlib import Path
import json
import random
from loguru import logger


@dataclass
class SyntheticFace:
    """Data class representing a synthetic face with gaze information."""
    face_id: int
    gaze_direction: str  # "left", "center", "right"
    confidence: float
    eye_positions: Dict[str, Tuple[float, float]]
    face_bbox: Tuple[int, int, int, int]
    landmarks: List[Tuple[int, int]]


class SyntheticGazeGenerator:
    """Generator for synthetic gaze estimation data."""
    
    def __init__(self, image_size: Tuple[int, int] = (640, 480)):
        """
        Initialize the synthetic data generator.
        
        Args:
            image_size: Size of generated images (width, height)
        """
        self.image_size = image_size
        self.face_templates = self._create_face_templates()
        self.eye_templates = self._create_eye_templates()
    
    def _create_face_templates(self) -> List[np.ndarray]:
        """Create basic face templates for synthetic data."""
        templates = []
        
        # Create a simple face template
        face_template = np.zeros((200, 200, 3), dtype=np.uint8)
        
        # Draw face outline (ellipse)
        cv2.ellipse(face_template, (100, 100), (80, 100), 0, 0, 360, (200, 180, 160), -1)
        
        # Draw eyes
        cv2.circle(face_template, (70, 80), 15, (255, 255, 255), -1)  # Left eye
        cv2.circle(face_template, (130, 80), 15, (255, 255, 255), -1)  # Right eye
        
        # Draw pupils
        cv2.circle(face_template, (70, 80), 8, (0, 0, 0), -1)  # Left pupil
        cv2.circle(face_template, (130, 80), 8, (0, 0, 0), -1)  # Right pupil
        
        # Draw nose
        cv2.ellipse(face_template, (100, 120), (10, 15), 0, 0, 360, (180, 160, 140), -1)
        
        # Draw mouth
        cv2.ellipse(face_template, (100, 150), (20, 10), 0, 0, 180, (150, 100, 100), -1)
        
        templates.append(face_template)
        return templates
    
    def _create_eye_templates(self) -> Dict[str, List[np.ndarray]]:
        """Create eye templates for different gaze directions."""
        templates = {
            'left': [],
            'center': [],
            'right': []
        }
        
        # Create eye templates for different gaze directions
        for direction in ['left', 'center', 'right']:
            eye_template = np.zeros((60, 80, 3), dtype=np.uint8)
            
            # Draw eye outline
            cv2.ellipse(eye_template, (40, 30), (35, 20), 0, 0, 360, (255, 255, 255), -1)
            
            # Draw pupil based on gaze direction
            if direction == 'left':
                pupil_x = 25  # Left side
            elif direction == 'right':
                pupil_x = 55  # Right side
            else:  # center
                pupil_x = 40  # Center
            
            cv2.circle(eye_template, (pupil_x, 30), 8, (0, 0, 0), -1)
            
            templates[direction].append(eye_template)
        
        return templates
    
    def generate_synthetic_face(self, gaze_direction: str, face_id: int = 0) -> SyntheticFace:
        """
        Generate a synthetic face with specified gaze direction.
        
        Args:
            gaze_direction: Desired gaze direction ("left", "center", "right")
            face_id: Unique identifier for the face
            
        Returns:
            SyntheticFace object with gaze information
        """
        # Random face position
        face_width, face_height = 200, 200
        face_x = random.randint(50, self.image_size[0] - face_width - 50)
        face_y = random.randint(50, self.image_size[1] - face_height - 50)
        
        # Generate landmarks (simplified 68-point model)
        landmarks = self._generate_landmarks(face_x, face_y, face_width, face_height)
        
        # Calculate eye positions based on gaze direction
        left_eye_center = landmarks[36]  # Approximate left eye center
        right_eye_center = landmarks[42]  # Approximate right eye center
        
        # Adjust pupil positions based on gaze direction
        pupil_offset = 15
        if gaze_direction == "left":
            left_pupil_pos = (left_eye_center[0] - pupil_offset, left_eye_center[1])
            right_pupil_pos = (right_eye_center[0] - pupil_offset, right_eye_center[1])
        elif gaze_direction == "right":
            left_pupil_pos = (left_eye_center[0] + pupil_offset, left_eye_center[1])
            right_pupil_pos = (right_eye_center[0] + pupil_offset, right_eye_center[1])
        else:  # center
            left_pupil_pos = left_eye_center
            right_pupil_pos = right_eye_center
        
        # Calculate confidence based on gaze direction clarity
        confidence = random.uniform(0.7, 0.95)
        
        return SyntheticFace(
            face_id=face_id,
            gaze_direction=gaze_direction,
            confidence=confidence,
            eye_positions={
                'left': left_pupil_pos,
                'right': right_pupil_pos
            },
            face_bbox=(face_x, face_y, face_width, face_height),
            landmarks=landmarks
        )
    
    def _generate_landmarks(self, face_x: int, face_y: int, face_width: int, face_height: int) -> List[Tuple[int, int]]:
        """Generate synthetic facial landmarks."""
        landmarks = []
        
        # Generate 68 landmarks (simplified)
        for i in range(68):
            if i < 17:  # Jaw line
                x = face_x + int((i / 16) * face_width)
                y = face_y + face_height - 20
            elif i < 22:  # Right eyebrow
                x = face_x + int(((i - 17) / 4) * face_width * 0.3) + face_width * 0.6
                y = face_y + 40
            elif i < 27:  # Left eyebrow
                x = face_x + int(((i - 22) / 4) * face_width * 0.3) + face_width * 0.1
                y = face_y + 40
            elif i < 36:  # Nose
                x = face_x + face_width // 2 + random.randint(-5, 5)
                y = face_y + 80 + (i - 27) * 5
            elif i < 42:  # Left eye
                x = face_x + 70 + (i - 36) * 5
                y = face_y + 80 + random.randint(-3, 3)
            elif i < 48:  # Right eye
                x = face_x + 130 + (i - 42) * 5
                y = face_y + 80 + random.randint(-3, 3)
            else:  # Mouth
                x = face_x + face_width // 2 + (i - 48) * 3
                y = face_y + 150 + random.randint(-2, 2)
            
            landmarks.append((x, y))
        
        return landmarks
    
    def generate_dataset(self, num_samples: int = 1000, output_dir: str = "data/synthetic") -> pd.DataFrame:
        """
        Generate a synthetic dataset of gaze estimation data.
        
        Args:
            num_samples: Number of samples to generate
            output_dir: Directory to save the dataset
            
        Returns:
            DataFrame containing the synthetic dataset
        """
        logger.info(f"Generating {num_samples} synthetic gaze samples...")
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        data = []
        gaze_directions = ["left", "center", "right"]
        
        for i in range(num_samples):
            # Randomly select gaze direction
            gaze_direction = random.choice(gaze_directions)
            
            # Generate synthetic face
            synthetic_face = self.generate_synthetic_face(gaze_direction, i)
            
            # Create data entry
            entry = {
                'sample_id': i,
                'gaze_direction': gaze_direction,
                'confidence': synthetic_face.confidence,
                'face_id': synthetic_face.face_id,
                'face_x': synthetic_face.face_bbox[0],
                'face_y': synthetic_face.face_bbox[1],
                'face_width': synthetic_face.face_bbox[2],
                'face_height': synthetic_face.face_bbox[3],
                'left_pupil_x': synthetic_face.eye_positions['left'][0],
                'left_pupil_y': synthetic_face.eye_positions['left'][1],
                'right_pupil_x': synthetic_face.eye_positions['right'][0],
                'right_pupil_y': synthetic_face.eye_positions['right'][1],
                'landmarks': json.dumps(synthetic_face.landmarks)
            }
            
            data.append(entry)
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Save dataset
        csv_path = output_path / "synthetic_gaze_dataset.csv"
        df.to_csv(csv_path, index=False)
        
        json_path = output_path / "synthetic_gaze_dataset.json"
        df.to_json(json_path, orient='records', indent=2)
        
        logger.info(f"Dataset saved to {csv_path} and {json_path}")
        
        # Generate summary statistics
        self._generate_dataset_summary(df, output_path)
        
        return df
    
    def _generate_dataset_summary(self, df: pd.DataFrame, output_path: Path) -> None:
        """Generate summary statistics for the dataset."""
        summary = {
            'total_samples': len(df),
            'gaze_direction_distribution': df['gaze_direction'].value_counts().to_dict(),
            'confidence_stats': {
                'mean': float(df['confidence'].mean()),
                'std': float(df['confidence'].std()),
                'min': float(df['confidence'].min()),
                'max': float(df['confidence'].max())
            },
            'face_position_stats': {
                'face_x_mean': float(df['face_x'].mean()),
                'face_y_mean': float(df['face_y'].mean()),
                'face_width_mean': float(df['face_width'].mean()),
                'face_height_mean': float(df['face_height'].mean())
            }
        }
        
        summary_path = output_path / "dataset_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Dataset summary saved to {summary_path}")
    
    def generate_test_images(self, num_images: int = 50, output_dir: str = "data/synthetic/images") -> List[str]:
        """
        Generate test images with synthetic faces.
        
        Args:
            num_images: Number of test images to generate
            output_dir: Directory to save images
            
        Returns:
            List of generated image file paths
        """
        logger.info(f"Generating {num_images} test images...")
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        image_paths = []
        gaze_directions = ["left", "center", "right"]
        
        for i in range(num_images):
            # Create blank image
            image = np.zeros((self.image_size[1], self.image_size[0], 3), dtype=np.uint8)
            image.fill(128)  # Gray background
            
            # Randomly select gaze direction
            gaze_direction = random.choice(gaze_directions)
            
            # Generate synthetic face
            synthetic_face = self.generate_synthetic_face(gaze_direction, i)
            
            # Draw face on image
            self._draw_synthetic_face(image, synthetic_face)
            
            # Save image
            image_filename = f"synthetic_face_{i:04d}_{gaze_direction}.jpg"
            image_path = output_path / image_filename
            cv2.imwrite(str(image_path), image)
            
            image_paths.append(str(image_path))
        
        logger.info(f"Generated {len(image_paths)} test images in {output_path}")
        return image_paths
    
    def _draw_synthetic_face(self, image: np.ndarray, synthetic_face: SyntheticFace) -> None:
        """Draw a synthetic face on the image."""
        face_x, face_y, face_width, face_height = synthetic_face.face_bbox
        
        # Draw face outline
        cv2.ellipse(image, 
                   (face_x + face_width//2, face_y + face_height//2),
                   (face_width//2, face_height//2),
                   0, 0, 360, (200, 180, 160), -1)
        
        # Draw eyes
        left_eye_pos = synthetic_face.eye_positions['left']
        right_eye_pos = synthetic_face.eye_positions['right']
        
        cv2.circle(image, (int(left_eye_pos[0]), int(left_eye_pos[1])), 15, (255, 255, 255), -1)
        cv2.circle(image, (int(right_eye_pos[0]), int(right_eye_pos[1])), 15, (255, 255, 255), -1)
        
        # Draw pupils
        cv2.circle(image, (int(left_eye_pos[0]), int(left_eye_pos[1])), 8, (0, 0, 0), -1)
        cv2.circle(image, (int(right_eye_pos[0]), int(right_eye_pos[1])), 8, (0, 0, 0), -1)
        
        # Draw nose
        nose_x = face_x + face_width // 2
        nose_y = face_y + face_height // 2 + 20
        cv2.ellipse(image, (nose_x, nose_y), (10, 15), 0, 0, 360, (180, 160, 140), -1)
        
        # Draw mouth
        mouth_x = face_x + face_width // 2
        mouth_y = face_y + face_height - 30
        cv2.ellipse(image, (mouth_x, mouth_y), (20, 10), 0, 0, 180, (150, 100, 100), -1)
        
        # Add gaze direction label
        label = f"Gaze: {synthetic_face.gaze_direction}"
        cv2.putText(image, label, (face_x, face_y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def main():
    """Main function to generate synthetic dataset."""
    generator = SyntheticGazeGenerator()
    
    # Generate dataset
    df = generator.generate_dataset(num_samples=1000)
    
    # Generate test images
    image_paths = generator.generate_test_images(num_images=50)
    
    print(f"Generated dataset with {len(df)} samples")
    print(f"Generated {len(image_paths)} test images")
    print("Dataset saved to data/synthetic/")


if __name__ == "__main__":
    main()
