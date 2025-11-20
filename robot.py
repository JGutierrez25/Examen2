import cv2
import numpy as np
import mediapipe as mp
import math
import argparse
import os

# -------------------------------------------------------
# Utilidades
# -------------------------------------------------------

def angle_between(a, b, c):
    """Ángulo entre tres puntos a-b-c (para el codo)."""
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cosang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))

def to_px(lm, w, h):
    """Convierte coordenadas normalizadas a píxeles."""
    return int(lm.x * w), int(lm.y * h)

def dist(a, b):
    """Calcula la distancia euclidiana entre dos puntos."""
    return np.linalg.norm(np.array(a) - np.array(b))


# -------------------------------------------------------
# Clasificador de Estado por Brazo
# -------------------------------------------------------

def classify_arm(shoulder, elbow, wrist, hip):
    """Retorna 'up', 'down' o 'extended' para un brazo."""
    sx, sy = shoulder
    wx, wy = wrist

    # Ángulo codo
    elbow_angle = angle_between(shoulder, elbow, wrist)

    # Dirección hombro→muñeca
    vx = wx - sx
    vy = sy - wy
    shoulder_wrist_angle = math.degrees(math.atan2(vy, vx))

    # Ratio horizontal
    arm_len = dist(shoulder, elbow) + dist(elbow, wrist)
    hor_ratio = abs(wx - sx) / max(1.0, arm_len)

    # --- LÓGICA ---
    if elbow_angle > 150 and hor_ratio > 0.55:
        return "extended"

    if wy < sy:
        return "up"

    if wy > hip[1] or shoulder_wrist_angle < -60:
        return "down"

    return "down"


# -------------------------------------------------------
# Histeresis
# -------------------------------------------------------

class StateSmoother:
    def __init__(self, confirm_frames=4):
        self.confirm_frames = confirm_frames
        self.counter = 0
        self.current = None

    def update(self, new_state):
        if new_state == self.current:
            self.counter = min(self.counter + 1, self.confirm_frames)
            return self.current

        self.counter -= 1
        if self.counter <= 0:
            self.current = new_state
            self.counter = self.confirm_frames

        return self.current


# -------------------------------------------------------
# Main
# -------------------------------------------------------

def main(video_path=None):

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

    # Abrir cámara o video
    cap = cv2.VideoCapture(0 if video_path is None else video_path)

    if not cap.isOpened():
        print("ERROR: No se pudo abrir cámara o video.")
        return

    # Cargar imágenes del robot
    images = {}
    directory = "robot"
    required_states = [
        "both_down", "both_up", "both_extended",
        "right_up_left_down", "right_up_left_extended", "right_extended_left_down",
        "left_up_right_down", "left_up_right_extended", "left_extended_right_down"
    ]

    if os.path.isdir(directory):
        for name in required_states:
            path = os.path.join(directory, name + ".png")
            if os.path.exists(path):
                images[name] = cv2.imread(path)
        print(f"Imágenes cargadas: {list(images.keys())}")
    else:
        print(f"ERROR: No existe carpeta 'robot/'")
        return

    smoother = StateSmoother()

    # Loop
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        left_state = "down"
        right_state = "down"

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark

            ls = to_px(lm[11], w, h)
            le = to_px(lm[13], w, h)
            lw = to_px(lm[15], w, h)

            rs = to_px(lm[12], w, h)
            re = to_px(lm[14], w, h)
            rw = to_px(lm[16], w, h)

            lh = to_px(lm[23], w, h)
            rh = to_px(lm[24], w, h)

            left_state  = classify_arm(ls, le, lw, lh)
            right_state = classify_arm(rs, re, rw, rh)

            for (x, y) in [ls, le, lw, rs, re, rw]:
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        combined = f"{right_state}_{left_state}"
        combined = smoother.update(combined)

        print(f"Estado detectado → {combined}".ljust(40), end="\r")

        img_robot = images.get(combined, None)

        cv2.imshow("Camara", frame)

        if img_robot is not None:
            cv2.imshow("Robot", img_robot)
        else:
            cv2.imshow("Robot", np.zeros((400, 400, 3), dtype=np.uint8))

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


# -------------------------------------------------------
# CLI
# -------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None)
    args = parser.parse_args()
    main(args.video)
