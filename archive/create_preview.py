import cv2 as cv
import numpy as np
import os

def create_preview_mp4():
    # Use the undistorted alpha=0 video of vid4
    input_vid = "outputs/undistortion/undistorted_alpha0_vid4.mp4"
    output_vid = "outputs/undistortion/demo_preview.mp4"
    
    if not os.path.exists(input_vid):
        print(f"Input video {input_vid} not found.")
        return
    
    cap = cv.VideoCapture(input_vid)
    if not cap.isOpened(): return
    
    w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv.CAP_PROP_FPS)
    
    # We'll scale down to 50% for a lightweight preview
    sw, sh = w // 2, h // 2
    
    # Setup VideoWriter for a shorter duration (e.g., first 5 seconds)
    fourcc = cv.VideoWriter_fourcc(*'mp4v')
    
    # Corrected name error
    out = cv.VideoWriter(output_vid, fourcc, fps, (sw, sh))
    
    frame_count = 0
    max_frames = int(fps * 5) # 5 seconds
    
    while frame_count < max_frames:
        ret, frame = cap.read()
        if not ret: break
        
        small = cv.resize(frame, (sw, sh))
        out.write(small)
        frame_count += 1
        
    cap.release()
    out.release()
    print(f"Saved {output_vid}")

if __name__ == "__main__":
    create_preview_mp4()
