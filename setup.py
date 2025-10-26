#!/usr/bin/env python3
"""
Setup script for Gaze Estimation System.

This script downloads required model files and sets up the project structure.
"""

import os
import sys
import urllib.request
import bz2
from pathlib import Path
import argparse
from loguru import logger


def download_dlib_model(model_url: str, output_path: str) -> bool:
    """
    Download and extract dlib model file.
    
    Args:
        model_url: URL to download the model from
        output_path: Path to save the extracted model
        
    Returns:
        True if successful, False otherwise
    """
    try:
        logger.info(f"Downloading model from {model_url}")
        
        # Create models directory
        model_path = Path(output_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Download compressed file
        compressed_path = str(model_path) + ".bz2"
        urllib.request.urlretrieve(model_url, compressed_path)
        
        # Extract compressed file
        logger.info("Extracting model file...")
        with bz2.BZ2File(compressed_path, 'rb') as source:
            with open(model_path, 'wb') as target:
                target.write(source.read())
        
        # Remove compressed file
        os.remove(compressed_path)
        
        logger.info(f"Model saved to {model_path}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to download model: {e}")
        return False


def setup_project_structure() -> None:
    """Create necessary project directories."""
    directories = [
        "data/raw",
        "data/processed", 
        "data/synthetic",
        "models",
        "logs",
        "config"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {directory}")


def create_sample_config() -> None:
    """Create a sample configuration file."""
    config_content = """# Sample Configuration for Gaze Estimation System
model:
  face_detector: "dlib"
  landmark_predictor_path: "models/shape_predictor_68_face_landmarks.dat"
  gaze_method: "pupil_position"
  left_eye_indices: [36, 37, 38, 39, 40, 41]
  right_eye_indices: [42, 43, 44, 45, 46, 47]

camera:
  device_id: 0
  width: 640
  height: 480
  fps: 30

gaze_detection:
  left_threshold: 0.35
  right_threshold: 0.65
  binary_threshold: 70
  min_contour_area: 10

ui:
  show_eye_regions: true
  show_gaze_direction: true
  font_scale: 1.0
  font_thickness: 2
  eye_region_color: [255, 0, 0]
  gaze_text_color: [0, 255, 0]
  uncertain_color: [0, 0, 255]

logging:
  level: "INFO"
  file: "logs/gaze_estimation.log"
  max_file_size: "10MB"
  backup_count: 5

performance:
  use_gpu: false
  skip_frames: 0
  max_faces: 5
"""
    
    config_path = Path("config/sample_config.yaml")
    with open(config_path, 'w') as f:
        f.write(config_content)
    
    logger.info(f"Sample configuration created: {config_path}")


def check_dependencies() -> bool:
    """Check if required dependencies are installed."""
    required_packages = [
        'cv2',
        'dlib', 
        'numpy',
        'torch',
        'streamlit',
        'pandas',
        'plotly',
        'loguru',
        'pyyaml'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'dlib':
                import dlib
            elif package == 'numpy':
                import numpy
            elif package == 'torch':
                import torch
            elif package == 'streamlit':
                import streamlit
            elif package == 'pandas':
                import pandas
            elif package == 'plotly':
                import plotly
            elif package == 'loguru':
                import loguru
            elif package == 'pyyaml':
                import yaml
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        logger.error(f"Missing required packages: {', '.join(missing_packages)}")
        logger.error("Please install them using: pip install -r requirements.txt")
        return False
    
    logger.info("All required dependencies are installed")
    return True


def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description="Setup Gaze Estimation System")
    parser.add_argument('--skip-model', action='store_true', 
                       help='Skip downloading dlib model')
    parser.add_argument('--skip-deps', action='store_true',
                       help='Skip dependency check')
    
    args = parser.parse_args()
    
    logger.info("Setting up Gaze Estimation System...")
    
    # Setup project structure
    setup_project_structure()
    
    # Create sample config
    create_sample_config()
    
    # Check dependencies
    if not args.skip_deps:
        if not check_dependencies():
            sys.exit(1)
    
    # Download dlib model
    if not args.skip_model:
        model_url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
        model_path = "models/shape_predictor_68_face_landmarks.dat"
        
        if Path(model_path).exists():
            logger.info("dlib model already exists, skipping download")
        else:
            if not download_dlib_model(model_url, model_path):
                logger.warning("Failed to download dlib model. You can download it manually from:")
                logger.warning("http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
    
    logger.info("Setup completed successfully!")
    logger.info("\nNext steps:")
    logger.info("1. Run the web interface: streamlit run web_app/app.py")
    logger.info("2. Or use the CLI: python src/cli.py --mode camera")
    logger.info("3. Generate synthetic data: python src/cli.py --mode synthetic")


if __name__ == "__main__":
    main()
