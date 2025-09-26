# Webcam OOP Application 🎥

This project is a Python-based interactive **OpenCV application** that demonstrates multiple computer vision techniques.  
It uses an **object-oriented architecture** where each "mode" represents a different image-processing function.

---
---

## 📥 Installation

Clone the repository from GitHub:


### Step 1: Clone repo
git clone https://github.com/Samir4456/Computer-Vision--A1.git
cd Computer-Vision--A1

### Step 2: Sync dependencies with uv
uv sync

### Step 3: Run the application
uv run python app.py




## 🚀 Features / Modes

You can switch between different modes while the webcam is running using **keyboard keys**.  

### Mode List:

1. **RGB Mode (Press `1`)**
   - Displays the original webcam feed in RGB (default).

2. **Grey Mode (Press `2`)**
   - Converts the feed to grayscale and displays it.

3. **HSV Mode (Press `3`)**
   - Converts the feed to HSV color space, then back to BGR for display.

4. **Contrast & Brightness (Press `4`)**
   - Adjust contrast and brightness interactively with trackbars.
   - Trackbars:
     - `Contrast` (0.0–2.0)
     - `Brightness` (-100–100)

5. **Histogram Mode (Press `5`)**
   - Shows live histograms (R, G, B) alongside the webcam feed.

6. **Gaussian Filter (Press `6`)**
   - Applies a Gaussian blur to the frame.
   - Adjustable kernel size via trackbar.

7. **Bilateral Filter (Press `7`)**
   - Smooths the image while preserving edges.
   - Adjustable parameters:
     - `d`
     - `SigmaColor`
     - `SigmaSpace`

8. **Canny Edge Detection (Press `8`)**
   - Detects edges using Canny algorithm.
   - Adjustable thresholds:
     - `Threshold1`
     - `Threshold2`

9. **Hough Line Detection (Press `9`)**
   - Detects straight lines in the scene.
   - Adjustable parameters:
     - Canny thresholds
     - Hough transform thresholds
     - Min line length
     - Max line gap

10. **Panorama Mode (Press `0`)**
    - Allows capturing multiple frames and stitching them into a panorama.
    - Keys while in Panorama mode:
      - `S`: Start/Stop capturing
      - `SPACE`: Capture a frame
      - `T`: Stitch images into panorama
      - `C`: Clear captured frames

11. **Transform Mode (Press `q`)**
    - Apply translation, rotation, and scaling transformations.
    - Controlled via trackbars:
      - `TransX` / `TransY`
      - `Rotation`
      - `Scale`

12. **Calibration Mode (Press `w`)**
    - Camera calibration using a 9×6 chessboard pattern.
    - Auto-captures frames every 2s until 20 good captures.
    - Saves calibration data into `calibration.npz`.

13. **AR Model Mode (Press `e`)**
    - Detects **ArUco markers** and overlays a 3D model (`trex_model.obj` by default).
    - Requires camera calibration for accurate overlay.
    - If no calibration is found, uses defaults.

---

## 🎮 Controls

- **Mode Switching:**
  - `1` → RGB  
  - `2` → Grey  
  - `3` → HSV  
  - `4` → Contrast & Brightness  
  - `5` → Histogram  
  - `6` → Gaussian Filter  
  - `7` → Bilateral Filter  
  - `8` → Canny Edge Detection  
  - `9` → Hough Line Detection  
  - `0` → Panorama Mode  
  - `q` → Transform Mode  
  - `w` → Calibration Mode  
  - `e` → AR Model Mode  

- **Special Keys:**
  - `ESC` → Exit the application  
  - Panorama-specific:
    - `S` → Start/Stop capture
    - `SPACE` → Capture photo
    - `T` → Stitch
    - `C` → Clear  

---

## 🛠 Requirements

- Python 3.12.11
- OpenCV (`cv2`)
- Numpy

Install dependencies with:
```bash
pip install opencv-python numpy
