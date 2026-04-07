import cv2 as cv
import numpy as np
import os
import json

def draw_frog(img, mtx, dist, rvec, tvec, frame_idx, square_size=25.0):
    """
    Draws an animated frog jumping from square to square.
    """
    # Animation parameters
    fps = 30.0
    t = frame_idx / fps
    jump_duration = 0.6 # seconds for one jump
    pause_duration = 0.4 # seconds between jumps
    cycle_duration = jump_duration + pause_duration
    
    total_squares = 8
    # Which square we are at
    jump_idx = int(t / cycle_duration) % (total_squares * 2)
    
    # Current phase within a single jump/pause cycle
    phase = (t % cycle_duration)
    
    # Direction and square positions
    # Squares are from 0 to total_squares
    if jump_idx < total_squares:
        start_sq = jump_idx
        end_sq = jump_idx + 1
        direction = 1
    else:
        start_sq = total_squares * 2 - jump_idx
        end_sq = start_sq - 1
        direction = -1
        
    # Jump or Pause
    if phase < jump_duration:
        # Jumping
        jump_phase = phase / jump_duration
        pos_x = (start_sq + (end_sq - start_sq) * jump_phase) * square_size
        # pos_z is the vertical position (height)
        jump_height = square_size * 1.5
        pos_z = -4 * jump_height * jump_phase * (1 - jump_phase)
        is_jumping = True
    else:
        # Pausing at the square center
        pos_x = end_sq * square_size
        pos_z = 0
        is_jumping = False
        
    pos_y = 2.5 * square_size
    
    # Frog body and features
    body_radius = square_size * 0.4
    eye_radius = square_size * 0.15
    
    # 1. Draw Legs (back legs)
    # When jumping, legs extend. When pausing, they are bent.
    tuck = np.sin((phase / jump_duration) * np.pi) if is_jumping else 0
    leg_ext = square_size * 0.3 * (1 - tuck)
    
    def project_and_draw_line(p1, p2, color, thickness=2):
        pts = np.vstack((p1, p2))
        imgpts, _ = cv.projectPoints(pts, rvec, tvec, mtx, dist)
        pt1 = tuple(imgpts[0].ravel().astype(int))
        pt2 = tuple(imgpts[1].ravel().astype(int))
        cv.line(img, pt1, pt2, color, thickness)

    # Back legs (bent)
    leg_color = (34, 139, 34) # Forest Green
    # Left back leg
    p_hip_l = [pos_x - body_radius*0.5, pos_y - body_radius*0.5, pos_z - body_radius*0.5]
    p_knee_l = [pos_x - body_radius*1.2, pos_y - body_radius*0.8, pos_z - body_radius - leg_ext]
    p_foot_l = [pos_x - body_radius*0.8, pos_y - body_radius*0.6, pos_z]
    project_and_draw_line(p_hip_l, p_knee_l, leg_color, 3)
    project_and_draw_line(p_knee_l, p_foot_l, leg_color, 3)
    
    # Right back leg
    p_hip_r = [pos_x - body_radius*0.5, pos_y + body_radius*0.5, pos_z - body_radius*0.5]
    p_knee_r = [pos_x - body_radius*1.2, pos_y + body_radius*0.8, pos_z - body_radius - leg_ext]
    p_foot_r = [pos_x - body_radius*0.8, pos_y + body_radius*0.6, pos_z]
    project_and_draw_line(p_hip_r, p_knee_r, leg_color, 3)
    project_and_draw_line(p_knee_r, p_foot_r, leg_color, 3)

    # 2. Draw Body (Main green ellipse/circle)
    body_center = np.float32([[pos_x, pos_y, pos_z - body_radius]])
    imgpts_body, _ = cv.projectPoints(body_center, rvec, tvec, mtx, dist)
    center_body = tuple(imgpts_body[0].ravel().astype(int))
    cv.circle(img, center_body, int(body_radius * 1.5), (50, 205, 50), -1) # Lime Green
    cv.circle(img, center_body, int(body_radius * 1.5), (0, 100, 0), 2) # Dark Green border

    # 3. Draw Eyes (Big white circles with black pupils)
    eye_offset_x = body_radius * 0.4 * direction
    eye_offset_y = body_radius * 0.5
    eye_h = pos_z - body_radius * 1.8
    
    for side in [-1, 1]:
        eye_pos = np.float32([[pos_x + eye_offset_x, pos_y + side * eye_offset_y, eye_h]])
        imgpts_eye, _ = cv.projectPoints(eye_pos, rvec, tvec, mtx, dist)
        center_eye = tuple(imgpts_eye[0].ravel().astype(int))
        cv.circle(img, center_eye, int(eye_radius * 1.2), (255, 255, 255), -1)
        cv.circle(img, center_eye, int(eye_radius * 0.6), (0, 0, 0), -1)

def generate_final_strategy():
    calib_path = "outputs/calibration/calibration_result.json"
    if not os.path.exists(calib_path):
        print("Calibration result not found.")
        return
    
    with open(calib_path, 'r') as f:
        data = json.load(f)
    
    mtx = np.array(data['camera_matrix'])
    dist = np.array(data['dist_coeffs'])
    pattern_size = (9, 6)
    
    # 1. REQUIRED DEMO
    cap = cv.VideoCapture("data/raw/vid1.mp4")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        gray = cv.cvtColor(gray_frame := cv.cvtColor(frame, cv.COLOR_BGR2GRAY), cv.COLOR_GRAY2BGR) # Dummy to use gray
        ret_cb, corners = cv.findChessboardCorners(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), pattern_size, None)
        if ret_cb:
            h, w = frame.shape[:2]
            new_mtx, _ = cv.getOptimalNewCameraMatrix(mtx, dist, (w, h), 0, (w, h))
            undistorted = cv.undistort(frame, mtx, dist, None, new_mtx)
            cv.imwrite("outputs/figures/chessboard_required_comparison.png", np.hstack((frame, undistorted)))
            break
    cap.release()

    # 2. JUMPING FROG VIDEO & SUMMARY
    cap = cv.VideoCapture("data/raw/vid1.mp4")
    w, h = int(cap.get(cv.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv.CAP_PROP_FPS)
    
    output_path = "outputs/undistortion/frog_jump_demo.mp4"
    fourcc = cv.VideoWriter_fourcc(*'mp4v')
    out = cv.VideoWriter(output_path, fourcc, fps, (w, h))
    
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2) * 25.0
    
    frames_for_summary = []
    
    frame_idx = 0
    print("Generating Jumping Frog Video...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        ret_cb, corners = cv.findChessboardCorners(gray, pattern_size, None)
        
        if ret_cb:
            criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            ret_pnp, rvec, tvec = cv.solvePnP(objp, corners2, mtx, dist)
            if ret_pnp:
                draw_frog(frame, mtx, dist, rvec, tvec, frame_idx)
                # Capture summary frames (mid-jump or at squares)
                if frame_idx in [20, 45, 75, 105]:
                    frames_for_summary.append(frame.copy())
        
        out.write(frame)
        frame_idx += 1
        if frame_idx > 200: break # Longer for more jumps
        
    cap.release()
    out.release()

    # 3. GENERATE SUMMARY IMAGE
    if len(frames_for_summary) >= 4:
        h_s, w_s = frames_for_summary[0].shape[:2]
        collage = np.zeros((h_s, w_s, 3), dtype=np.uint8)
        sh, sw = h_s // 2, w_s // 2
        for i in range(4):
            r, c = i // 2, i % 2
            collage[r*sh:(r+1)*sh, c*sw:(c+1)*sw] = cv.resize(frames_for_summary[i], (sw, sh))
        cv.imwrite("outputs/figures/frog_jump_summary.png", collage)
        print("Saved: outputs/figures/frog_jump_summary.png")

if __name__ == "__main__":
    os.makedirs("outputs/figures", exist_ok=True)
    os.makedirs("outputs/undistortion", exist_ok=True)
    generate_final_strategy()
