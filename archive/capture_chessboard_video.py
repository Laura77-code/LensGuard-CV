import cv2 as cv
import argparse
import os
import time
from datetime import datetime

def main():
    parser = argparse.ArgumentParser(description="Capture chessboard video for calibration.")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--output-dir", type=str, default="data/raw", help="Directory to save the recorded video (default: data/raw)")
    parser.add_argument("--fps", type=float, default=20.0, help="Target FPS for recording (default: 20.0)")
    parser.add_argument("--codec", type=str, default="XVID", choices=["XVID", "MP4V", "MJPG"], help="Video codec (default: XVID)")
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    cap = cv.VideoCapture(args.camera_index)
    if not cap.isOpened():
        print(f"Error: Could not open camera {args.camera_index}")
        return

    # Window settings
    win_name = "Chessboard Video Capture"
    cv.namedWindow(win_name)
    
    recording = False
    out = None
    flip_h = False
    
    print("Controls:")
    print("  SPACE - Start/Stop Recording")
    print("  F     - Toggle Horizontal Flip")
    print("  ESC   - Exit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break
            
        if flip_h:
            frame = cv.flip(frame, 1)
            
        display_frame = frame.copy()
        
        # Add overlay
        h, w = display_frame.shape[:2]
        status_color = (0, 0, 255) if recording else (0, 255, 0)
        status_text = "RECORDING" if recording else "PREVIEW"
        
        cv.putText(display_frame, f"Mode: {status_text}", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv.putText(display_frame, "SPACE: Rec/Stop | F: Flip | ESC: Exit", (10, h - 20), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        if recording:
            # Draw a blinking red circle for recording indicator
            if int(time.time() * 2) % 2 == 0:
                cv.circle(display_frame, (w - 30, 30), 10, (0, 0, 255), -1)
            
            if out is not None:
                out.write(frame)
                
        cv.imshow(win_name, display_frame)
        
        key = cv.waitKey(1) & 0xFF
        if key == 27: # ESC
            break
        elif key == ord(' '): # SPACE
            recording = not recording
            if recording:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_filename = os.path.join(args.output_dir, f"chessboard_{timestamp}.avi")
                fourcc = cv.VideoWriter_fourcc(*args.codec)
                out = cv.VideoWriter(output_filename, fourcc, args.fps, (frame.shape[1], frame.shape[0]))
                print(f"Started recording to: {output_filename}")
            else:
                if out is not None:
                    out.release()
                    out = None
                print("Stopped recording.")
        elif key == ord('f'): # F
            flip_h = not flip_h
            print(f"Horizontal flip: {'ON' if flip_h else 'OFF'}")

    cap.release()
    if out is not None:
        out.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()
