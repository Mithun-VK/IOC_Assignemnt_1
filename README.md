Object Tracking Using Color Segmentation
A comprehensive Python project for real-time object tracking using HSV color segmentation and OpenCV contour detection.

Features
Real-time Color Tracking: Track colored objects using webcam or video files

HSV Color Space: More robust color detection compared to RGB

Trajectory Drawing: Visualize object movement path

Multiple Color Support: Pre-configured ranges for common colors

Interactive Controls: Switch colors and reset trajectory in real-time

HSV Range Finder: Calibration tool to find optimal color ranges

Noise Filtering: Morphological operations to reduce detection noise

Minimum Area Filtering: Ignore small unwanted objects

Quick Start
1. Installation
bash
# Clone or create project directory
mkdir color_object_tracking
cd color_object_tracking

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
2. Basic Usage
bash
# Find optimal HSV ranges for your objects
python src/hsv_range_finder.py

# Start basic color tracking
python src/color_tracker.py

# Track specific colors
python src/color_tracker.py --color green --buffer 100

# Multi-object tracking
python src/multi_object_tracker.py

# Educational demos
python src/color_detection_demo.py
Project Structure
text
color_object_tracking/
├── src/                      # Main source code
│   ├── color_tracker.py      # Single object tracking
│   ├── hsv_range_finder.py   # HSV calibration tool
│   ├── multi_object_tracker.py # Multiple object tracking
│   └── color_detection_demo.py # Educational demos
├── config/                   # Configuration files
├── output/                   # Generated outputs
├── sample_videos/           # Test videos
└── requirements.txt         # Dependencies
How It Works
1. Color Space Conversion
Converts BGR to HSV for better color isolation

HSV separates color from lighting conditions

2. Color Masking
Creates binary mask using HSV ranges

Applies morphological operations to reduce noise

3. Contour Detection
Finds object boundaries in binary mask

Filters by area to ignore small objects

4. Object Tracking
Calculates object centroids

Maintains trajectory history

Draws bounding boxes and paths

Keyboard Controls
Color Tracker
q - Quit application

r - Reset trajectory

c - Change color being tracked

HSV Range Finder
1-6 - Color presets (blue, green, red, yellow, orange, purple)

p - Print current HSV values

q - Quit application

Supported Colors
Blue: HSV([100, 50, 50], [130, 255, 255])

Green: HSV([40, 50, 50], [80, 255, 255])

Red: HSV([0, 50, 50], [10, 255, 255])

Yellow: HSV([20, 50, 50], [30, 255, 255])

Orange: HSV([10, 50, 50], [20, 255, 255])

Purple: HSV([130, 50, 50], [160, 255, 255])

Applications
Robotics: Object following and manipulation

Sports Analysis: Ball tracking in games

Surveillance: Monitoring colored objects

Quality Control: Industrial inspection

Education: Computer vision learning

Contributing
Fork the repository

Create a feature branch

Make your changes

Add tests for new functionality

Submit a pull request

License
This project is licensed under the MIT License - see the LICENSE file for details.

Troubleshooting
Common Issues
Camera not detected: Check permissions and try different camera indices (0, 1, 2)

Poor color detection: Use HSV Range Finder to calibrate ranges for your lighting

Performance issues: Reduce frame size or buffer size in configuration

Import errors: Ensure virtual environment is activated and dependencies are installed

Author
Created as an educational project for learning computer vision and object tracking techniques.

Acknowledgments
OpenCV community for excellent computer vision library

Python community for comprehensive ecosystem

Computer vision researchers for foundational algorithms