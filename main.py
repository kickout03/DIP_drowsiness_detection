import cv2
import mediapipe as mp
from scipy.spatial import distance as dist
import pygame
import numpy as np
import time

# --- Variables ---
ear_history = []
closed_eye_frames = 0
total_frames = 0

start_time = time.time()

# --- Mediapipe ---
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- Config ---
EAR_THRESHOLD = 0.20
CONSECUTIVE_FRAMES = 20

# --- Alarm ---
pygame.mixer.init()
try:
    alarm_sound = pygame.mixer.Sound("alert.wav")
except:
    print("Warning: alert.wav not found.")
    alarm_sound = None

# --- Eye indices ---
L_EYE = [33, 160, 158, 133, 153, 144]
R_EYE = [362, 385, 387, 263, 373, 380]

def calculate_ear(eye_landmarks):
    v1 = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
    v2 = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
    h = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
    return (v1 + v2) / (2.0 * h)

# --- Camera ---
cap = cv2.VideoCapture(0)
frame_counter = 0
alarm_on = False

print("System Starting... Press 'q' to exit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)

    # --- CLAHE ---
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # --- Edge Detection (with blur) ---
    blur = cv2.GaussianBlur(enhanced, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    # Convert edges to 3-channel
    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    # --- Combine CLAHE + edges ---
    processed_frame = cv2.addWeighted(
        cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR), 0.9,
        edges_colored, 0.1,
        0
    )

    # --- Toggle Original / Processed ---
    current_time = time.time()
    if int(current_time - start_time) % 20 < 10:
        base_frame = frame.copy()
        label = "Original"
    else:
        base_frame = processed_frame.copy()
        label = "Processed (CLAHE + Edges)"

    # ✅ IMPORTANT: Use ORIGINAL frame for detection
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    display_frame = base_frame.copy()

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape

            l_pts = [(int(face_landmarks.landmark[i].x * w),
                      int(face_landmarks.landmark[i].y * h)) for i in L_EYE]

            r_pts = [(int(face_landmarks.landmark[i].x * w),
                      int(face_landmarks.landmark[i].y * h)) for i in R_EYE]

            avg_ear = (calculate_ear(l_pts) + calculate_ear(r_pts)) / 2.0

            # --- Smoothing ---
            ear_history.append(avg_ear)
            if len(ear_history) > 10:
                ear_history.pop(0)

            smooth_ear = sum(ear_history) / len(ear_history)

            # --- Drowsiness Alert ---
            if smooth_ear < EAR_THRESHOLD:
                frame_counter += 1
                if frame_counter >= CONSECUTIVE_FRAMES:
                    cv2.putText(display_frame, "DROWSINESS ALERT!",
                                (50, 150), cv2.FONT_HERSHEY_SIMPLEX,
                                1.2, (0, 0, 255), 3)
                    if alarm_sound and not alarm_on:
                        alarm_sound.play(-1)
                        alarm_on = True
            else:
                frame_counter = 0
                if alarm_on:
                    alarm_sound.stop()
                    alarm_on = False

            # --- PERCLOS ---
            total_frames += 1
            if smooth_ear < EAR_THRESHOLD:
                closed_eye_frames += 1

            perclos = (closed_eye_frames / total_frames) * 100 if total_frames > 0 else 0

            # --- Display Metrics ---
            cv2.putText(display_frame, f"EAR: {smooth_ear:.2f}",
                        (30, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)

            cv2.putText(display_frame, f"PERCLOS: {perclos:.2f}%",
                        (30, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 0), 2)

            # --- Draw Face Mesh ---
            mp_drawing.draw_landmarks(
                display_frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_CONTOURS,
                None,
                mp_drawing_styles.get_default_face_mesh_contours_style()
            )

    # --- Label ---
    cv2.putText(display_frame, label, (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # --- Resize for comparison ---
    orig_small = cv2.resize(frame, (400, 300))
    proc_small = cv2.resize(processed_frame, (400, 300))

    cv2.putText(orig_small, "Original", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(proc_small, "CLAHE + Edges", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    comparison = np.hstack((orig_small, proc_small))

    # --- Show Windows ---
    cv2.imshow("Comparison View", comparison)
    cv2.imshow("Drowsiness Detector", display_frame)
    # cv2.imshow("Edges", edges)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()