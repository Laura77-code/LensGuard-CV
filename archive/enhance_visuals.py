import cv2 as cv
import numpy as np
import os
import json

def generate_enhanced_visuals():
    # Load calibration data
    calib_path = "outputs/calibration/calibration_result.json"
    if not os.path.exists(calib_path):
        print("Calibration result not found.")
        return
    
    with open(calib_path, 'r') as f:
        calib_data = json.load(f)
    
    mtx = np.array(calib_data['camera_matrix'])
    dist = np.array(calib_data['dist_coeffs'])
    
    # 1. Export Calibration Detection Summary (16 frames)
    # We'll re-run a quick detection on the calibration videos to get frames
    vids = ["data/raw/vid1.mp4", "data/raw/vid2.mp4"]
    detections = []
    pattern_size = (9, 6)
    
    for vid_path in vids:
        cap = cv.VideoCapture(vid_path)
        if not cap.isOpened(): continue
        
        f_idx = 0
        while cap.isOpened() and len(detections) < 100:
            ret, frame = cap.read()
            if not ret: break
            
            if f_idx % 20 == 0: # Sample every 20 frames
                gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                ret_cb, corners = cv.findChessboardCorners(gray, pattern_size, None)
                if ret_cb:
                    cv.drawChessboardCorners(frame, pattern_size, corners, True)
                    detections.append(frame.copy())
            f_idx += 1
        cap.release()
    
    if len(detections) >= 16:
        # Select 16 diverse frames (simple sampling)
        indices = np.linspace(0, len(detections)-1, 16, dtype=int)
        selected = [detections[i] for i in indices]
        
        h, w = selected[0].shape[:2]
        collage = np.zeros((h, w, 3), dtype=np.uint8)
        sh, sw = h // 4, w // 4
        for i, img in enumerate(selected):
            r, c = i // 4, i % 4
            small = cv.resize(img, (sw, sh))
            collage[r*sh:(r+1)*sh, c*sw:(c+1)*sw] = small
        
        cv.imwrite("outputs/figures/detection_summary_16.png", collage)
        print("Saved outputs/figures/detection_summary_16.png")

    # 2. Extract 4 Representative Frames from Demo Video (vid4)
    demo_vid = "data/raw/vid4.mp4"
    cap = cv.VideoCapture(demo_vid)
    if cap.isOpened():
        total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        # Pick 4 frames at 20%, 40%, 60%, 80%
        frame_indices = [int(total_frames * p) for p in [0.2, 0.4, 0.6, 0.8]]
        
        for i, target_idx in enumerate(frame_indices):
            cap.set(cv.CAP_PROP_POS_FRAMES, target_idx)
            ret, frame = cap.read()
            if ret:
                h, w = frame.shape[:2]
                # Undistort with alpha=0 (zoom/crop)
                new_mtx_0, _ = cv.getOptimalNewCameraMatrix(mtx, dist, (w, h), 0, (w, h))
                undistorted_0 = cv.undistort(frame, mtx, dist, None, new_mtx_0)
                
                # Undistort with alpha=1 (full pixels)
                new_mtx_1, _ = cv.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))
                undistorted_1 = cv.undistort(frame, mtx, dist, None, new_mtx_1)
                
                # Create side-by-side (alpha=0 is usually cleaner for demo)
                comp = np.hstack((frame, undistorted_0))
                cv.imwrite(f"outputs/figures/demo_frame_{i+1:02d}_comparison.png", comp)
                
                # Save alpha comparison for evaluation
                alpha_comp = np.hstack((undistorted_0, undistorted_1))
                cv.imwrite(f"outputs/figures/alpha_comparison_{i+1:02d}.png", alpha_comp)
        cap.release()
        print("Saved demo comparison frames.")

if __name__ == "__main__":
    generate_enhanced_visuals()
