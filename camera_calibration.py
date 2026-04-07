import cv2 as cv
import numpy as np
import argparse
import os
import json
import csv
from datetime import datetime

def is_duplicate(corners, prev_corners_list, threshold=20.0):
    """
    Checks if current corners are too similar to any previously selected corners.
    Uses average Euclidean distance between corresponding points.
    """
    for prev_corners in prev_corners_list:
        dist = np.mean(np.linalg.norm(corners - prev_corners, axis=2))
        if dist < threshold:
            return True
    return False

def select_diverse_frames(all_detections, max_frames=50):
    """
    Selects a diverse subset of frames based on spatial coverage.
    """
    if len(all_detections) <= max_frames:
        return all_detections
    
    centers = []
    for d in all_detections:
        centers.append(np.mean(d['corners'], axis=0)[0])
    
    centers = np.array(centers)
    grid_size = 4
    selected_indices = []
    
    min_c = np.min(centers, axis=0)
    max_c = np.max(centers, axis=0)
    norm_centers = (centers - min_c) / (max_c - min_c + 1e-6)
    
    grid = {}
    for i, c in enumerate(norm_centers):
        gx, gy = int(c[0] * (grid_size - 1)), int(c[1] * (grid_size - 1))
        cell = (gx, gy)
        if cell not in grid: grid[cell] = []
        grid[cell].append(i)
        
    while len(selected_indices) < max_frames and grid:
        for cell in list(grid.keys()):
            if grid[cell]:
                selected_indices.append(grid[cell].pop(0))
                if len(selected_indices) >= max_frames: break
            else:
                del grid[cell]
            
    return [all_detections[i] for i in sorted(selected_indices)]

def run_calibration_pipeline(video_paths, pattern_rows=6, pattern_cols=9, square_size=25.0, frame_step=10, max_total_frames=60):
    print(f"Starting polished calibration with: {video_paths}")
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    objp = np.zeros((pattern_rows * pattern_cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_cols, 0:pattern_rows].T.reshape(-1, 2) * square_size
    
    all_detections = []
    selected_corners = []
    img_size = None
    video_stats = {path: 0 for path in video_paths}
    
    for video_path in video_paths:
        cap = cv.VideoCapture(video_path)
        if not cap.isOpened(): continue
        
        f_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            if f_idx % frame_step == 0:
                gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                if img_size is None: img_size = gray.shape[::-1]
                
                # 1. Blur Filtering
                blur_val = cv.Laplacian(gray, cv.CV_64F).var()
                if blur_val < 80: # Slightly lower threshold for smartphone footage
                    f_idx += 1
                    continue
                
                ret_cb, corners = cv.findChessboardCorners(gray, (pattern_cols, pattern_rows), None)
                if ret_cb:
                    corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                    
                    # 2. Near-Duplicate Rejection
                    if not is_duplicate(corners2, selected_corners):
                        all_detections.append({
                            'objp': objp, 'corners': corners2, 
                            'frame': frame.copy(), 'source': video_path
                        })
                        selected_corners.append(corners2)
                        video_stats[video_path] += 1
            f_idx += 1
        cap.release()

    if not all_detections:
        print("Error: No valid chessboards detected.")
        return None

    # 3. Spatial Diversity Filtering
    final_detections = select_diverse_frames(all_detections, max_total_frames)
    print(f"Accepted {len(final_detections)} high-quality diverse frames.")

    objpoints = [d['objp'] for d in final_detections]
    imgpoints = [d['corners'] for d in final_detections]
    
    # 4. Calibration & Real RMS
    # ret is the REAL OpenCV RMS error
    ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, img_size, None, None)
    
    # 5. Diagnostic: Per-frame reprojection error
    per_frame_errors = []
    for i in range(len(objpoints)):
        imgpoints2, _ = cv.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        err = cv.norm(imgpoints[i], imgpoints2, cv.NORM_L2) / len(imgpoints2)
        per_frame_errors.append(err)
    
    mean_err = np.mean(per_frame_errors)
    max_err = np.max(per_frame_errors)

    return {
        'mtx': mtx, 'dist': dist, 'opencv_rms': ret, 
        'mean_err': mean_err, 'max_err': max_err,
        'img_size': img_size, 'valid_frames': len(final_detections),
        'video_stats': video_stats, 'detections': final_detections,
        'per_frame_errors': per_frame_errors
    }

def save_polished_results(res, output_dir="outputs/calibration"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("outputs/figures", exist_ok=True)
    
    # 1. JSON (Complete results)
    data = {
        "opencv_rms": float(res['opencv_rms']),
        "mean_reprojection_error": float(res['mean_err']),
        "max_reprojection_error": float(res['max_err']),
        "camera_matrix": res['mtx'].tolist(),
        "dist_coeffs": res['dist'].tolist(),
        "fx": float(res['mtx'][0, 0]), "fy": float(res['mtx'][1, 1]),
        "cx": float(res['mtx'][0, 2]), "cy": float(res['mtx'][1, 2]),
        "img_size": res['img_size'],
        "valid_frames": res['valid_frames'],
        "video_usage": res['video_stats']
    }
    with open(os.path.join(output_dir, "calibration_result.json"), 'w') as f:
        json.dump(data, f, indent=4)
        
    # 2. CSV
    with open(os.path.join(output_dir, "per_frame_errors.csv"), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["frame_idx", "reprojection_error"])
        for i, e in enumerate(res['per_frame_errors']):
            writer.writerow([i, e])
            
    # 3. Report
    report = f"""# Polished Camera Calibration Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Core Metrics
- **OpenCV RMS (True Error)**: {res['opencv_rms']:.6f}
- **Mean Reprojection Error**: {res['mean_err']:.6f}
- **Max Reprojection Error**: {res['max_err']:.6f}
- **Valid Frames**: {res['valid_frames']}
- **Resolution**: {res['img_size'][0]}x{res['img_size'][1]}

## Intrinsics
- **fx**: {data['fx']:.4f}
- **fy**: {data['fy']:.4f}
- **cx**: {data['cx']:.4f}
- **cy**: {data['cy']:.4f}

## Distortion Coefficients
{data['dist_coeffs'][0]}
"""
    with open(os.path.join(output_dir, "calibration_report.md"), 'w') as f:
        f.write(report)
        
    # 4. Summary Collage (16 frames)
    detections = res['detections']
    num_summary = min(16, len(detections))
    h, w = detections[0]['frame'].shape[:2]
    collage = np.zeros((h, w, 3), dtype=np.uint8)
    sh, sw = h // 4, w // 4
    for i in range(num_summary):
        r, c = i // 4, i % 4
        img = detections[i]['frame'].copy()
        cv.drawChessboardCorners(img, (9, 6), detections[i]['corners'], True)
        collage[r*sh:(r+1)*sh, c*sw:(c+1)*sw] = cv.resize(img, (sw, sh))
    cv.imwrite("outputs/figures/detection_summary_16.png", collage)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vids", nargs='+', required=True)
    args = parser.parse_args()
    res = run_calibration_pipeline(args.vids)
    if res:
        save_polished_results(res)
        print(f"Calibration successful! RMS: {res['opencv_rms']:.6f}")
