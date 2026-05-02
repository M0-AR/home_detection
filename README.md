# VisionArch: Intelligent Image Acquisition & Object Detection Suite

Welcome to **VisionArch**, a robust Python-based suite designed for seamless image acquisition, advanced object detection, and architectural analysis. Whether you are a data scientist building datasets, a developer integrating computer vision, or a business stakeholder exploring automated visual auditing, VisionArch provides the tools to bridge the gap between raw imagery and actionable insights.

---

## 🌟 Project Overview

VisionArch is a multi-purpose toolkit that combines the power of deep learning with traditional computer vision techniques. It empowers users to:
1.  **Automate Dataset Creation**: Rapidly download high-quality images from search engines.
2.  **State-of-the-Art Detection**: Identify and localize 80+ object categories using industry-leading Faster R-CNN models.
3.  **Architectural Intelligence**: Specialized modules for analyzing building features, roof slopes, and facade styles (Experimental).
4.  **Visual Verification**: Tools for measuring image similarity via Structural Similarity Index (SSIM).

---

## 🚀 Key Features

### 1. Object Detection Engine (`main.py`)
Utilizes **PyTorch** and **Torchvision** to run Faster R-CNN with a ResNet-50 FPN backbone.
- **Dual Model Support**: Toggle between standard V1 and the more accurate V2 architectures.
- **Real-time Annotation**: Automatic drawing of bounding boxes with class labels and confidence scores.
- **COCO Integration**: Out-of-the-box detection for 91 categories (people, vehicles, animals, household items, etc.).

### 2. Smart Acquisition & Analysis (`download-images-by-bing.py`)
- **Automated Downloader**: Bulk download images via Bing based on customizable queries.
- **Similarity Validation**: Integrated SSIM calculation to detect near-duplicate images or verify consistency across datasets.

### 3. Architectural Analysis (Experimental - `01/`)
Research-focused scripts for identifying specific architectural elements:
- **Style Classification**: ResNet/VGG based classification for house styles.
- **Geometry Detection**: Hough Transforms to detect roof slopes (e.g., 45-degree angles) and overhangs.
- **Facade Segmentation**: Color-based analysis and contour detection for brick walls and windows.

---

## 💼 Business Use Cases

*   **Real Estate & Insurance**: Automatically identify architectural styles and structural features from property photos.
*   **Retail Analytics**: Detect and count objects in store environments for inventory or traffic analysis.
*   **Dataset Bootstrapping**: Quickly gather thousands of labeled-ready images for niche computer vision training.

---

## 🛠 Technical Stack

- **Core**: Python 3.x
- **Deep Learning**: PyTorch, Torchvision
- **Computer Vision**: OpenCV (cv2)
- **Data Handling**: NumPy, Pillow (PIL)
- **Acquisition**: bing-image-downloader

---

## ⚙️ Installation & Setup

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/your-repo/visionarch.git
    cd visionarch
    ```

2.  **Install Dependencies**:
    ```bash
    pip install torch torchvision opencv-python numpy pillow bing-image-downloader
    ```

3.  **Directory Setup**:
    Ensure the following directories exist for input/output operations:
    ```bash
    mkdir input outputs dataset
    ```

---

## 📖 Usage Guide

### Object Detection
Run detection on a specific image:
```bash
python main.py --input home.jpg --model v2 --threshold 0.5
```
*   `--input`: Path to your image.
*   `--model`: Choose `v1` or `v2` (default).
*   `--threshold`: Confidence score cutoff (0.0 to 1.0).

### Image Downloading
Gather images for a specific query:
```bash
# Edit the query_string in download-images-by-bing.py and run:
python download-images-by-bing.py
```

---

## 📂 Repository Structure

- `main.py`: Primary CLI tool for object detection.
- `download-images-by-bing.py`: Image scraping and similarity checking.
- `01/`: Directory containing experimental architectural analysis logic.
- `home.jpg` / `image.jpg`: Sample images for demonstration.

---

## 🗺 Future Roadmap

- [ ] Integration of YOLOv8 for faster real-time processing.
- [ ] Automated CLI for the architectural analysis module.
- [ ] Web-based dashboard for drag-and-drop image auditing.

---

*Developed with ❤️ for the Computer Vision Community.*
