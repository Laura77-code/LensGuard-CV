import cv2 as cv
import numpy as np
import argparse
import os
import json

def load_calib(path):
    with open(path, 'r') as f:
        data = json.load(f)
    return np.array(data['camera_matrix']), np.array(data['dist_coeffs'])

def process_undistortion(input_path, mtx, dist, output_dir, alpha_vals=[0, 1]):
    cap = cv.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Could not open {input_path}")
        return
    
    w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv.CAP_PROP_FPS)
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("outputs/figures", exist_ok=True)
    
    # 1. Setup VideoWriters
    fourcc = cv.VideoWriter_fourcc(*'mp4v')
    out_alpha0 = cv.VideoWriter(os.path.join(output_dir, "undistorted_alpha0.mp4"), fourcc, fps, (w, h))
    out_alpha1 = cv.VideoWriter(os.path.join(output_dir, "undistorted_alpha1.mp4"), fourcc, fps, (w, h))
    
    # 2. Prepare Maps
    new_mtx0, _ = cv.getOptimalNewCameraMatrix(mtx, dist, (w, h), 0, (w, h))
    mapx0, mapy0 = cv.initUndistortRectifyMap(mtx, dist, None, new_mtx0, (w, h), 5)
    
    new_mtx1, _ = cv.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))
    mapx1, mapy1 = cv.initUndistortRectifyMap(mtx, dist, None, new_mtx1, (w, h), 5)
    
    # 3. Process Video & Extract 4 Frames
    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    demo_indices = [int(total_frames * p) for p in [0.2, 0.4, 0.6, 0.8]]
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        undist0 = cv.remap(frame, mapx0, mapy0, cv.INTER_LINEAR)
        undist1 = cv.remap(frame, mapx1, mapy1, cv.INTER_LINEAR)
        
        out_alpha0.write(undist0)
        out_alpha1.write(undist1)
        
        if frame_idx in demo_indices:
            i = demo_indices.index(frame_idx) + 1
            # Save Alpha=0 Comparison (Primary)
            comp0 = np.hstack((frame, undist0))
            cv.imwrite(f"outputs/figures/demo_frame_{i:02d}_comparison.png", comp0)
            # Save Alpha=1 Comparison (Full view)
            comp1 = np.hstack((frame, undist1))
            cv.imwrite(f"outputs/figures/demo_frame_{i:02d}_alpha1.png", comp1)
            
        frame_idx += 1
        
    cap.release()
    out_alpha0.release()
    out_alpha1.release()
    print("Undistortion demo completed. Exported videos and 4 comparison frames.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--calib", default="outputs/calibration/calibration_result.json")
    parser.add_argument("--out", default="outputs/undistortion")
    args = parser.parse_args()
    
    mtx, dist = load_calib(args.calib)
    process_undistortion(args.input, mtx, dist, args.out)
