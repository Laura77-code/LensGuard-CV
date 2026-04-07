# LensGuard-CV: Professional Camera Calibration & AR Showcase

A production-quality Computer Vision project for camera calibration, lens distortion correction, and 3D pose estimation. This project features a robust calibration pipeline and a fun Augmented Reality (AR) showcase with an animated frog jumping across a chessboard.

## 🐸 Main Showcase: Jumping Frog AR
Using the computed camera matrix and distortion coefficients, we performed 3D pose estimation (`solvePnP`) to anchor an animated frog that jumps discretely between the squares of the chessboard.

### Frog Jump Sequence
![Frog Jump Summary](outputs/figures/frog_jump_summary.png)

*Sequence of the frog leaping from one square to the next. [View Full Video](outputs/undistortion/frog_jump_demo.mp4)*

---

## Camera Calibration Results
Calibration was performed using two chessboard videos (**vid1.mp4** and **vid2.mp4**) captured with a personal smartphone. The chessboard was printed on A4 paper and attached to a rigid flat surface to ensure geometric integrity.

| Parameter | Value |
|-----------|-------|
| **Focal Length (fx)** | 548.0273 |
| **Focal Length (fy)** | 544.2991 |
| **Principal Point (cx)** | 219.6621 |
| **Principal Point (cy)** | 449.5237 |
| **OpenCV RMS (True Error)** | **0.2030** |
| **Mean Reprojection Error** | 0.0274 |
| **Valid Frames Used** | 16 |
| **Image Resolution** | 478 x 850 |

**Distortion Coefficients:**
`[0.0381, -0.2148, -0.0057, -0.0022, 0.3177]`

### Calibration Detection Summary
The collage below showcases 16 representative frames used for calibration. Each frame displays successfully detected and refined chessboard corners, ensuring spatial coverage across the image plane and diverse orientations.

![Detection Summary](outputs/figures/detection_summary_16.png)

---

## Required Homework Demo: Undistortion
This section satisfies the homework requirement for lens distortion correction. The comparison below shows a raw chessboard frame vs. its rectified version (alpha=0).

![Chessboard Comparison](outputs/figures/chessboard_required_comparison.png)

*Before (Left) vs. After (Right). Note how the curved grid lines are straightened.*

---

## Features
- **Polished Calibration**: Uses `cv.calibrateCamera` with subpixel refinement and blur filtering.
- **Robust Selection**: Near-duplicate rejection and spatial diversity sampling.
- **3D Animation**: Discrete jump physics (square to square) anchored to the board.
- **Automated Reporting**: Generates JSON results and visual summary collages.

## Project Structure
```text
LensGuard-CV/
├── camera_calibration.py        # Core calibration pipeline
├── distortion_correction.py      # Distortion correction utility
├── generate_chessboard.py       # Pattern generation utility
├── utils.py                     # Helper functions
├── requirements.txt             # Dependencies
├── README.md                    # Documentation
├── .gitignore                   # Git exclusion rules
└── outputs/
    ├── calibration/             # REAL results (JSON, MD Report, CSV)
    ├── undistortion/            # AR Video (Frog jump demo)
    └── figures/                 # Comparison images and frog sequence summary
```

## Usage Commands
```powershell
# 1. Calibrate using chessboard videos
py camera_calibration.py --vids data/raw/vid1.mp4 data/raw/vid2.mp4

# 2. Run distortion correction on a video
py distortion_correction.py --input data/raw/vid4.mp4
```

---
**Author**: Laura Morales
**Repository**: LensGuard-CV
