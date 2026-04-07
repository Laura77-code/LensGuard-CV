import cv2
import numpy as np
import argparse
import os

def generate_chessboard(rows, cols, square_size_px, margin_px=50):
    """
    Generates a chessboard pattern.
    
    Args:
        rows (int): Number of inner corners in rows (squares - 1).
        cols (int): Number of inner corners in columns (squares - 1).
        square_size_px (int): Size of each square in pixels.
        margin_px (int): Margin around the chessboard in pixels.
        
    Returns:
        np.ndarray: The chessboard image.
    """
    # Total squares are (rows + 1) x (cols + 1)
    # But OpenCV calibration uses inner corners.
    # To have 'rows x cols' inner corners, we need '(rows + 1) x (cols + 1)' squares.
    
    img_rows = (rows + 1) * square_size_px + 2 * margin_px
    img_cols = (cols + 1) * square_size_px + 2 * margin_px
    
    # Create white background
    image = np.ones((img_rows, img_cols), dtype=np.uint8) * 255
    
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                y = margin_px + r * square_size_px
                x = margin_px + c * square_size_px
                image[y:y+square_size_px, x:x+square_size_px] = 0
                
    return image

def main():
    parser = argparse.ArgumentParser(description="Generate a printable chessboard pattern.")
    parser.add_argument("--rows", type=int, default=6, help="Number of inner corners in rows (default: 6)")
    parser.add_argument("--cols", type=int, default=9, help="Number of inner corners in columns (default: 9)")
    parser.add_argument("--square-size", type=int, default=100, help="Square size in pixels (default: 100)")
    parser.add_argument("--output", type=str, default="assets/sample_layouts/chessboard.png", help="Output path (default: assets/sample_layouts/chessboard.png)")
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    print(f"Generating chessboard with {args.rows}x{args.cols} inner corners...")
    chessboard = generate_chessboard(args.rows, args.cols, args.square_size)
    
    cv2.imwrite(args.output, chessboard)
    print(f"Chessboard saved to: {args.output}")
    print(f"Pattern size for calibration: {args.cols}x{args.rows} (width x height inner corners)")

if __name__ == "__main__":
    main()
