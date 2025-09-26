import cv2
import numpy as np
import time
# ---------- Base Mode Class ----------
class Mode:
    def __init__(self, name: str):
        self.name = name
    
    def setup(self, window_name: str):
        pass

    def apply(self, frame: np.ndarray) -> np.ndarray:
        return frame

    def cleanup(self):
        """Called when mode is deactivated. Override if needed."""
        pass

# ---------- Specific Modes ----------
class RGBMode(Mode):
    def __init__(self):
        super().__init__("RGB")
    
    def apply(self, frame):
        return frame

class GreyMode(Mode):
    def __init__(self):
        super().__init__("Grey")
    
    def apply(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

class HSVMode(Mode):
    def __init__(self):
        super().__init__("HSV")
    
    def apply(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # convert back to BGR for display so it looks meaningful in the GUI
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

class ContrastBrightnessMode(Mode):
    def __init__(self):
        super().__init__("Contrast & Brightness")
        self.control_window = "Controls - ContrastBrightness"
        self.initialized = False
    
    def setup(self, window_name: str):
        if not self.initialized:
            cv2.namedWindow(self.control_window)
            cv2.createTrackbar("Contrast", self.control_window, 100, 200, lambda x: None)
            cv2.createTrackbar("Brightness", self.control_window, 100, 200, lambda x: None)
            self.initialized = True
    
    def apply(self, frame):
        contrast = cv2.getTrackbarPos("Contrast", self.control_window) / 100.0
        brightness = cv2.getTrackbarPos("Brightness", self.control_window) - 100
        return cv2.convertScaleAbs(frame, alpha=contrast, beta=brightness)

    def cleanup(self):
        cv2.destroyWindow(self.control_window)
        self.initialized = False

class HistogramMode(Mode):
    def __init__(self):
        super().__init__("Histogram")
    
    def apply(self, frame):
        h, w = 300, 256
        hist_img = np.zeros((h, w, 3), dtype=np.uint8)

        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
        for i, col in enumerate(colors):
            hist = cv2.calcHist([frame], [i], None, [256], [0, 256])
            cv2.normalize(hist, hist, 0, h, cv2.NORM_MINMAX)
            hist = hist.flatten()

            for x in range(1, 256):
                cv2.line(hist_img,
                         (x-1, h - int(hist[x-1])),
                         (x,   h - int(hist[x])),
                         col, 1)

        hist_img = cv2.resize(hist_img, (w, frame.shape[0]))
        combined = np.hstack((frame, hist_img))
        return combined

class GaussianFilterMode(Mode):
    def __init__(self):
        super().__init__("Gaussian Filter")
        self.control_window = "Controls - Gaussian"
        self.initialized = False
    
    def setup(self, window_name: str):
        if not self.initialized:
            cv2.namedWindow(self.control_window)
            cv2.createTrackbar("Kernel", self.control_window, 1, 20, lambda x: None)
            self.initialized = True
    
    def apply(self, frame):
        k = cv2.getTrackbarPos("Kernel", self.control_window)
        k = max(1, k)
        if k % 2 == 0:
            k += 1
        return cv2.GaussianBlur(frame, (k, k), 0)

    def cleanup(self):
        cv2.destroyWindow(self.control_window)
        self.initialized = False

class BilateralFilterMode(Mode):
    def __init__(self):
        super().__init__("Bilateral Filter")
        self.control_window = "Controls - Bilateral"
        self.initialized = False
    
    def setup(self, window_name: str):
        if not self.initialized:
            cv2.namedWindow(self.control_window)
            cv2.createTrackbar("d", self.control_window, 5, 15, lambda x: None)
            cv2.createTrackbar("SigmaColor", self.control_window, 75, 200, lambda x: None)
            cv2.createTrackbar("SigmaSpace", self.control_window, 75, 200, lambda x: None)
            self.initialized = True
    
    def apply(self, frame):
        d = max(1, cv2.getTrackbarPos("d", self.control_window))
        sigmaColor = cv2.getTrackbarPos("SigmaColor", self.control_window)
        sigmaSpace = cv2.getTrackbarPos("SigmaSpace", self.control_window)
        return cv2.bilateralFilter(frame, d, sigmaColor, sigmaSpace)

    def cleanup(self):
        cv2.destroyWindow(self.control_window)
        self.initialized = False

class CannyEdgeMode(Mode):
    def __init__(self):
        super().__init__("Canny Edge Detection")
        self.control_window = "Controls - Canny"
        self.initialized = False
    
    def setup(self, window_name: str):
        if not self.initialized:
            cv2.namedWindow(self.control_window)
            cv2.createTrackbar("Threshold1", self.control_window, 100, 500, lambda x: None)
            cv2.createTrackbar("Threshold2", self.control_window, 200, 500, lambda x: None)
            self.initialized = True
    
    def apply(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        t1 = cv2.getTrackbarPos("Threshold1", self.control_window)
        t2 = cv2.getTrackbarPos("Threshold2", self.control_window)
        edges = cv2.Canny(gray, t1, t2)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    def cleanup(self):
        cv2.destroyWindow(self.control_window)
        self.initialized = False

class HoughLinesMode(Mode):
    def __init__(self):
        super().__init__("Hough Line Detection")
        self.control_window = "Controls - HoughLines"
        self.initialized = False
    
    def setup(self, window_name: str):
        if not self.initialized:
            cv2.namedWindow(self.control_window)
            cv2.createTrackbar("Threshold1", self.control_window, 50, 500, lambda x: None)
            cv2.createTrackbar("Threshold2", self.control_window, 150, 500, lambda x: None)
            cv2.createTrackbar("HoughThresh", self.control_window, 50, 200, lambda x: None)
            cv2.createTrackbar("MinLineLen", self.control_window, 50, 200, lambda x: None)
            cv2.createTrackbar("MaxLineGap", self.control_window, 10, 100, lambda x: None)
            self.initialized = True
    
    def apply(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        t1 = cv2.getTrackbarPos("Threshold1", self.control_window)
        t2 = cv2.getTrackbarPos("Threshold2", self.control_window)
        hough_thresh = max(1, cv2.getTrackbarPos("HoughThresh", self.control_window))
        min_len = cv2.getTrackbarPos("MinLineLen", self.control_window)
        max_gap = cv2.getTrackbarPos("MaxLineGap", self.control_window)

        edges = cv2.Canny(gray, t1, t2)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, hough_thresh,
                                minLineLength=min_len, maxLineGap=max_gap)

        result = frame.copy()
        if lines is not None:
            for x1, y1, x2, y2 in lines[:, 0]:
                cv2.line(result, (x1, y1), (x2, y2), (0, 0, 255), 2)
        return result

    def cleanup(self):
        cv2.destroyWindow(self.control_window)
        self.initialized = False

# ---------- Panorama Mode (Mode 10) ----------
class PanoramaMode(Mode):
    """
    Mode 10 - Panorama:
     - Press 's' to START/STOP capture
     - Press SPACE to TAKE a photo while capture is started
     - Press 't' to STITCH the captured photos into a panorama
     - Press 'c' to CLEAR captured photos
    """
    def __init__(self):
        super().__init__("Panorama")
        self.capturing = False
        self.captured = []  # list of BGR images
        # ORB detector and BFMatcher (Hamming)
        self.detector = cv2.ORB_create(4000)
        self.matcher = cv2.BFMatcher_create(cv2.NORM_HAMMING, crossCheck=False)
        self.last_stitched = None

    def setup(self, window_name: str):
        pass

    def apply(self, frame):
        # Overlay instructions and capture count
        disp = frame.copy()
        h, w = frame.shape[:2]
        cv2.putText(disp, "Mode 10: Panorama", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)
        cv2.putText(disp, "S: Start/Stop  SPACE: Capture  T: Stitch  C: Clear", (20, h-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1, cv2.LINE_AA)
        status = "CAPTURING" if self.capturing else "IDLE"
        cv2.putText(disp, f"Status: {status}  Photos: {len(self.captured)}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0) if self.capturing else (0,200,200), 2)
        # If there's a last stitched panorama, show a small preview at top-right
        if self.last_stitched is not None:
            ph = 120
            pw = int(self.last_stitched.shape[1] * ph / self.last_stitched.shape[0])
            if pw > 10 and ph > 10 and pw < w-20:
                preview = cv2.resize(self.last_stitched, (pw, ph))
                disp[10:10+ph, w-pw-10:w-10] = preview
                cv2.rectangle(disp, (w-pw-10,10), (w-10,10+ph), (0,255,0), 2)
        return disp

    def cleanup(self):
        # keep captured data until cleared explicitly
        pass

    def toggle_capture(self):
        self.capturing = not self.capturing
        print(f"[Panorama] capturing: {self.capturing}")

    def take_photo(self, frame):
        if self.capturing:
            self.captured.append(frame.copy())
            print(f"[Panorama] Captured photo #{len(self.captured)}")

    def clear_photos(self):
        self.captured = []
        self.last_stitched = None
        cv2.destroyWindow("Panorama Result")
        print("[Panorama] Cleared captured photos & preview")

    def stitch(self):
        if len(self.captured) < 2:
            print("[Panorama] Need at least 2 images to stitch")
            return None
        print(f"[Panorama] Stitching {len(self.captured)} images...")
        pano = self._stitch_images(self.captured)
        if pano is not None:
            self.last_stitched = pano
            cv2.imshow("Panorama Result", pano)
            cv2.waitKey(1)
            print("[Panorama] Stitching finished — result shown in 'Panorama Result' window")
        else:
            print("[Panorama] Stitching failed")
        return pano

    # ---------- stitching helpers ----------
    def _detect_and_extract(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kps, desc = self.detector.detectAndCompute(gray, None)
        return kps, desc

    def _match_features(self, d1, d2, ratio_thresh=0.75):
        if d1 is None or d2 is None:
            return []
        matches = self.matcher.knnMatch(d1, d2, k=2)
        good = []
        for m_n in matches:
            if len(m_n) != 2:
                continue
            m, n = m_n
            if m.distance < ratio_thresh * n.distance:
                good.append(m)
        return good

    def _stitch_images(self, imgs):
        n = len(imgs)
        kps_list = []
        descs_list = []
        for i in range(n):
            kps, desc = self._detect_and_extract(imgs[i])
            kps_list.append(kps)
            descs_list.append(desc)

        H_to_prev = [np.eye(3)]
        for i in range(1, n):
            matches = self._match_features(descs_list[i], descs_list[i-1])
            if len(matches) < 8:
                print(f"[Panorama] Not enough matches between image {i} and {i-1}: {len(matches)}")
                return None
            src_pts = np.float32([kps_list[i][m.queryIdx].pt for m in matches]).reshape(-1,1,2)
            dst_pts = np.float32([kps_list[i-1][m.trainIdx].pt for m in matches]).reshape(-1,1,2)
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if H is None:
                print(f"[Panorama] Homography estimation failed between image {i} and {i-1}")
                return None
            H_to_prev.append(H)

        # cumulative homographies to the first image
        H_cumulative = [np.eye(3)]
        for i in range(1, n):
            H_cumulative.append(H_cumulative[i-1] @ H_to_prev[i])

        # find canvas bounds
        corners = []
        for i in range(n):
            h, w = imgs[i].shape[:2]
            pts = np.array([[0,0],[w,0],[w,h],[0,h]], dtype=np.float32).reshape(-1,1,2)
            pts_w = cv2.perspectiveTransform(pts, H_cumulative[i])
            corners.append(pts_w.reshape(-1,2))

        all_pts = np.vstack(corners)
        min_x = np.floor(np.min(all_pts[:,0])).astype(int)
        min_y = np.floor(np.min(all_pts[:,1])).astype(int)
        max_x = np.ceil(np.max(all_pts[:,0])).astype(int)
        max_y = np.ceil(np.max(all_pts[:,1])).astype(int)

        trans = np.array([[1,0,-min_x],
                          [0,1,-min_y],
                          [0,0,1]], dtype=np.float64)

        canvas_w = max_x - min_x
        canvas_h = max_y - min_y
        if canvas_w <= 0 or canvas_h <= 0 or canvas_w > 30000 or canvas_h > 30000:
            print("[Panorama] Invalid canvas size or too large")
            return None

        acc = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
        weight = np.zeros((canvas_h, canvas_w), dtype=np.float32)

        for i in range(n):
            H = trans @ H_cumulative[i]
            warped = cv2.warpPerspective(imgs[i], H, (canvas_w, canvas_h))
            gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
            mask = (gray > 0).astype(np.float32)
            acc += warped.astype(np.float32) * mask[:,:,None]
            weight += mask

        w3 = weight[:,:,None]
        w3[w3 == 0] = 1.0
        result = (acc / w3).astype(np.uint8)

        gray_res = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        ys, xs = np.where(gray_res > 0)
        if len(xs) == 0 or len(ys) == 0:
            return result
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        cropped = result[y0:y1+1, x0:x1+1]
        return cropped

# ---------- Transform Mode (Mode 11) ----------
class TransformMode(Mode):
    """
    Mode 11 - Image Transformation:
      - Trackbars for translation (X, Y), rotation, and scaling.
      - Applies combined affine transform to webcam frames.
    """
    def __init__(self):
        super().__init__("Transform")
        self.control_window = "Controls - Transform"
        self.initialized = False

    def setup(self, window_name: str):
        if not self.initialized:
            cv2.namedWindow(self.control_window)
            cv2.createTrackbar("TransX", self.control_window, 100, 200, lambda x: None)  # center at 100 -> 0
            cv2.createTrackbar("TransY", self.control_window, 100, 200, lambda x: None)
            cv2.createTrackbar("Rotation", self.control_window, 0, 360, lambda x: None)
            cv2.createTrackbar("Scale", self.control_window, 100, 300, lambda x: None)  # 100 => 1.0
            self.initialized = True

    def apply(self, frame):
        h, w = frame.shape[:2]

        tx = cv2.getTrackbarPos("TransX", self.control_window) - 100  # -100..+100
        ty = cv2.getTrackbarPos("TransY", self.control_window) - 100
        angle = cv2.getTrackbarPos("Rotation", self.control_window)
        scale = cv2.getTrackbarPos("Scale", self.control_window) / 100.0

        center = (w // 2, h // 2)
        M_rot = cv2.getRotationMatrix2D(center, angle, scale)
        M_rot[0, 2] += tx
        M_rot[1, 2] += ty

        transformed = cv2.warpAffine(frame, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))

        # show small overlay text
        cv2.putText(transformed, f"Tx:{tx} Ty:{ty} Rot:{angle} Scale:{scale:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        return transformed

    def cleanup(self):
        cv2.destroyWindow(self.control_window)
        self.initialized = False


class CalibrationMode(Mode):
    """
    Mode 12 - Camera Calibration:
      - Show a 9x6 chessboard to the camera.
      - It will auto-capture ~20 good views every 2 seconds.
      - After enough images, it computes calibration and saves 'calibration.npz'.
      - Press 'c' to CLEAR captured images and restart.
      - Press 'q' to stop calibration mode.
    """
    def __init__(self):
        super().__init__("Calibration")
        self.CHESSBOARD_SIZE = (9, 6)
        self.SQUARE_SIZE_MM = 25
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

        objp = np.zeros((self.CHESSBOARD_SIZE[0] * self.CHESSBOARD_SIZE[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.CHESSBOARD_SIZE[0], 0:self.CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
        self.objp = objp * self.SQUARE_SIZE_MM

        self.objpoints = []
        self.imgpoints = []
        self.images_captured = 0
        self.TARGET_IMAGES = 20
        self.last_capture_time = time.time()
        self.done = False

    def setup(self, window_name: str):
        self.objpoints.clear()
        self.imgpoints.clear()
        self.images_captured = 0
        self.done = False
        print("[Calibration] Started. Show the chessboard to the camera...")

    def apply(self, frame):
        if self.done:
            cv2.putText(frame, "Calibration Done! Data saved.", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            return frame

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, self.CHESSBOARD_SIZE, None)
        disp = frame.copy()

        if ret:
            cv2.drawChessboardCorners(disp, self.CHESSBOARD_SIZE, corners, ret)
            if time.time() - self.last_capture_time > 2 and self.images_captured < self.TARGET_IMAGES:
                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)
                self.objpoints.append(self.objp)
                self.imgpoints.append(corners2)
                self.images_captured += 1
                self.last_capture_time = time.time()
                print(f"[Calibration] Captured {self.images_captured}/{self.TARGET_IMAGES}")

        # show status
        status = f"Captured: {self.images_captured}/{self.TARGET_IMAGES}"
        cv2.putText(disp, status, (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        if self.images_captured >= self.TARGET_IMAGES:
            self._calibrate(gray.shape[::-1])
            self.done = True

        return disp

    def _calibrate(self, img_size):
        print("[Calibration] Performing calibration...")
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(self.objpoints, self.imgpoints, img_size, None, None)
        if ret:
            np.savez('calibration.npz', mtx=mtx, dist=dist, rvecs=rvecs, tvecs=tvecs)
            print("[Calibration] Calibration successful! Saved to calibration.npz")
        else:
            print("[Calibration] Calibration failed!")

    def cleanup(self):
        print("[Calibration] Exiting calibration mode")


# ---------- OBJ Loader with Normalization ----------
class OBJ:
    def __init__(self, filename):
        self.vertices = []
        self.faces = []
        for line in open(filename, "r"):
            if line.startswith('v '):  # vertex
                parts = line.strip().split()
                self.vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith('f '):  # face
                parts = line.strip().split()
                face = []
                for p in parts[1:]:
                    face.append(int(p.split('/')[0]) - 1)
                self.faces.append(face)
        self.vertices = np.array(self.vertices, dtype=np.float32)

        # --- Center and Scale the model ---
        center = self.vertices.mean(axis=0)
        self.vertices -= center
        max_dim = np.max(np.linalg.norm(self.vertices, axis=1))
        if max_dim > 0:
            self.vertices = self.vertices / max_dim * 0.05  # scale to ~5 cm (marker size)

# ---------- AR Model Mode ----------
class ARModelMode(Mode):
    def __init__(self, obj_path="trex_model.obj"):
        super().__init__("AR Model")
        self.obj = OBJ(obj_path)
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.aruco_detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)

        # Load calibration if available
        self.mtx = np.eye(3)
        self.dist = np.zeros((1, 5))
        try:
            with np.load('calibration.npz') as X:
                self.mtx, self.dist = [X[i] for i in ('mtx','dist')]
                print("[ARModel] Loaded calibration data")
        except:
            print("[ARModel] No calibration found, using default.")

    def apply(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.aruco_detector.detectMarkers(gray)
        if ids is not None:
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(corners, 0.05, self.mtx, self.dist)

            # Project OBJ vertices
            imgpts, _ = cv2.projectPoints(self.obj.vertices, rvecs[0], tvecs[0], self.mtx, self.dist)
            imgpts = imgpts.reshape(-1, 2)

            # Remove invalid values
            imgpts = np.nan_to_num(imgpts, nan=0.0, posinf=0.0, neginf=0.0)
            imgpts = np.int32(imgpts)

            # Draw model faces
            for face in self.obj.faces:
                pts = imgpts[face]
                if len(pts) >= 3:  # valid polygon
                    cv2.fillConvexPoly(frame, pts, (0, 255, 0), lineType=cv2.LINE_AA)
                    cv2.polylines(frame, [pts], True, (0, 0, 0), 1, cv2.LINE_AA)

            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        else:
            cv2.putText(frame, "No ArUco detected", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        return frame



# ---------- Mode Manager ----------
class ModeManager:
    def __init__(self, window_name: str):
        self.window_name = window_name
        self.modes = {}
        self.current_mode = None
    
    def add_mode(self, key: int, mode: Mode):
        self.modes[key] = mode
    
    def set_mode(self, key: int):
        if self.current_mode:
            try:
                self.current_mode.cleanup()
            except Exception:
                pass
        
        if key in self.modes:
            self.current_mode = self.modes[key]
            self.current_mode.setup(self.window_name)
            print(f"Switched to Mode {key}: {self.current_mode.name}")
        else:
            print(f"Mode {key} not found")
    
    def apply(self, frame: np.ndarray) -> np.ndarray:
        if self.current_mode:
            return self.current_mode.apply(frame)
        return frame
    
    def get_mode_name(self) -> str:
        if self.current_mode:
            return self.current_mode.name
        return "None"

# ---------- Main Application ----------
def main():
    window_name = "Webcam OOP App"
    cv2.namedWindow(window_name)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot access webcam")
        return
    
    manager = ModeManager(window_name)
    manager.add_mode(1, RGBMode())
    manager.add_mode(2, GreyMode())
    manager.add_mode(3, HSVMode())
    manager.add_mode(4, ContrastBrightnessMode())
    manager.add_mode(5, HistogramMode())
    manager.add_mode(6, GaussianFilterMode())
    manager.add_mode(7, BilateralFilterMode())
    manager.add_mode(8, CannyEdgeMode())
    manager.add_mode(9, HoughLinesMode())
    manager.add_mode(10, PanoramaMode())   # mapped to key '0'
    manager.add_mode(11, TransformMode())  # mapped to key 'q'
    manager.add_mode(12, CalibrationMode()) #mapped to key'w'
    manager.add_mode(13, ARModelMode("trex_model.obj"))  # mapped to 'e'

    
    manager.set_mode(1)
    
    print("\nControls:")
    print("Press 1 → RGB Mode")
    print("Press 2 → Grey Mode")
    print("Press 3 → HSV Mode")
    print("Press 4 → Contrast & Brightness")
    print("Press 5 → Histogram")
    print("Press 6 → Gaussian Filter")
    print("Press 7 → Bilateral Filter")
    print("Press 8 → Canny Edge Detection")
    print("Press 9 → Hough Line Detection")
    print("Press 0 → Panorama Mode (Mode 10)")
    print("Press q → Transform Mode (Mode 11)")
    print("Press ESC → Exit")
    print("\nPanorama Mode Keys (while in Mode 10): S: Start/Stop  SPACE: Capture  T: Stitch  C: Clear")
    print("Transform Mode: use trackbars in 'Controls - Transform' window")

    # mapping of key ord to mode number
    key_to_mode = {
        ord('1'): 1, ord('2'): 2, ord('3'): 3, ord('4'): 4, ord('5'): 5,
        ord('6'): 6, ord('7'): 7, ord('8'): 8, ord('9'): 9,
        ord('0'): 10,  # use '0' for mode 10
        ord('q'): 11,  # 'q' for mode 11 (transform)
        ord('w'): 12,  # calibration mode
        ord('e'): 13   # ARModel mode

    }

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        display_frame = manager.apply(frame)
        
        cv2.putText(display_frame, f"Mode: {manager.get_mode_name()}",
                    (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 255), 2, cv2.LINE_AA)
        
        cv2.imshow(window_name, display_frame)
        
        key = cv2.waitKey(20) & 0xFF
        if key == 27:  # ESC
            break

        # Switch modes (mapped keys)
        if key in key_to_mode:
            manager.set_mode(key_to_mode[key])
            continue

        # Special handling for Mode 10 (Panorama)
        if manager.current_mode and isinstance(manager.current_mode, PanoramaMode):
            pm = manager.current_mode
            if key == ord('s') or key == ord('S'):
                pm.toggle_capture()
            elif key == ord(' '):  # space
                pm.take_photo(frame)
            elif key == ord('t') or key == ord('T'):
                pm.stitch()
            elif key == ord('c') or key == ord('C'):
                pm.clear_photos()
        # no extra key handling required for TransformMode since it uses trackbars

    cap.release()
    cv2.destroyAllWindows()
    print("Application Closed")

if __name__ == "__main__":
    main()
