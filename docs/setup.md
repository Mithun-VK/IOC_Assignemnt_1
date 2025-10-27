from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
name="color-object-tracking",
version="1.0.0",
author="Color Tracking Project",
author_email="contact@example.com",
description="Real-time object tracking using HSV color segmentation and OpenCV",
long_description=long_description,
long_description_content_type="text/markdown",
url="https://github.com/username/color-object-tracking",
packages=find_packages(),
classifiers=[
"Development Status :: 4 - Beta",
"Intended Audience :: Developers",
"Intended Audience :: Education",
"Intended Audience :: Science/Research",
"License :: OSI Approved :: MIT License",
"Operating System :: OS Independent",
"Programming Language :: Python :: 3",
"Programming Language :: Python :: 3.7",
"Programming Language :: Python :: 3.8",
"Programming Language :: Python :: 3.9",
"Programming Language :: Python :: 3.10",
"Programming Language :: Python :: 3.11",
"Topic :: Scientific/Engineering :: Image Recognition",
"Topic :: Software Development :: Libraries :: Python Modules",
"Topic :: Multimedia :: Video :: Capture",
],
python_requires=">=3.7",
install_requires=requirements,
extras_require={
"dev": [
"pytest>=7.3.0",
"black>=23.0.0",
"flake8>=6.0.0",
"pylint>=2.17.0",
],
"docs": [
"sphinx>=6.0.0",
"sphinx-rtd-theme>=1.2.0",
],
},
entry_points={
"console_scripts": [
"color-tracker=src.color_tracker:main",
"hsv-finder=src.hsv_range_finder:main",
"multi-tracker=src.multi_object_tracker:main",
],
},
keywords="computer-vision, object-tracking, opencv, hsv, color-segmentation, real-time",
project_urls={
"Bug Reports": "https://github.com/username/color-object-tracking/issues",
"Source": "https://github.com/username/color-object-tracking",
"Documentation": "https://color-object-tracking.readthedocs.io/",
},
)
