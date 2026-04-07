import cv2 as cv
import numpy as np
import os
import json

def generate_new_demo_strategy():
    # 1. Cargar calibración
    calib_path = "outputs/calibration/calibration_result.json"
    if not os.path.exists(calib_path):
        print("Calibración no encontrada.")
        return
    
    with open(calib_path, 'r') as f:
        data = json.load(f)
    
    mtx = np.array(data['camera_matrix'])
    dist = np.array(data['dist_coeffs'])
    
    # 2. Generar DEMO PRINCIPAL (Chessboard Undistortion)
    # Buscamos un frame con distorsión visible en vid1
    cap = cv.VideoCapture("data/raw/vid1.mp4")
    pattern_size = (9, 6)
    found_frame = False
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        ret_cb, corners = cv.findChessboardCorners(gray, pattern_size, None)
        
        if ret_cb:
            h, w = frame.shape[:2]
            # Rectificar con alpha=0
            new_mtx, roi = cv.getOptimalNewCameraMatrix(mtx, dist, (w, h), 0, (w, h))
            undistorted = cv.undistort(frame, mtx, dist, None, new_mtx)
            
            # Comparación lado a lado
            comparison = np.hstack((frame, undistorted))
            cv.imwrite("outputs/figures/chessboard_main_comparison.png", comparison)
            print("Guardado: outputs/figures/chessboard_main_comparison.png")
            found_frame = True
            break
    cap.release()

    # 3. BONUS AR (Cubo 3D sobre el tablero)
    if found_frame:
        # Definir puntos 3D del cubo (lado de 2 unidades de cuadrado)
        # El origen (0,0,0) es la esquina superior izquierda detectada
        size = 50.0 # asumiendo cuadrados de 25mm, el cubo es de 50mm
        axis = np.float32([[0,0,0], [size,0,0], [size,size,0], [0,size,0],
                           [0,0,-size],[size,0,-size],[size,size,-size],[0,size,-size]])
        
        # Necesitamos los puntos del objeto para solvePnP
        objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2) * 25.0 # asumiendo 25mm

        # Re-detectar en el mismo frame para asegurar correspondencia
        ret_pnp, rvec, tvec = cv.solvePnP(objp, corners, mtx, dist)
        
        if ret_pnp:
            # Proyectar puntos del cubo
            imgpts, _ = cv.projectPoints(axis, rvec, tvec, mtx, dist)
            imgpts = np.int32(imgpts).reshape(-1, 2)
            
            # Dibujar base
            ar_frame = frame.copy()
            cv.drawContours(ar_frame, [imgpts[:4]], -1, (0, 255, 0), 3)
            # Dibujar pilares
            for i, j in zip(range(4), range(4, 8)):
                cv.line(ar_frame, tuple(imgpts[i]), tuple(imgpts[j]), (255, 0, 0), 3)
            # Dibujar techo
            cv.drawContours(ar_frame, [imgpts[4:]], -1, (0, 0, 255), 3)
            
            cv.imwrite("outputs/figures/ar_bonus_frame.png", ar_frame)
            print("Guardado: outputs/figures/ar_bonus_frame.png")

if __name__ == "__main__":
    generate_new_demo_strategy()
