import cv2
import mediapipe as mp
from scipy.spatial import distance as dist
import pygame
import numpy as np

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
# --- DIRECT IMPORTS TO FIX ATTRIBUTE ERROR ---

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- Configuration ---
EAR_THRESHOLD = 0.20
CONSECUTIVE_FRAMES = 30

# --- Initialize Pygame for Alarm ---
pygame.mixer.init()
try:
    alarm_sound = pygame.mixer.Sound("alert.wav")
except:
    print("Warning: alert.wav not found. Sound will not play.")
    alarm_sound = None

# Indices for Eyes in Mediapipe Refined Mesh
L_EYE = [33, 160, 158, 133, 153, 144]
R_EYE = [362, 385, 387, 263, 373, 380]

def calculate_ear(eye_landmarks):
    v1 = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
    v2 = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
    h = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
    return (v1 + v2) / (2.0 * h)

cap = cv2.VideoCapture(0)
frame_counter = 0
alarm_on = False

print("System Starting... Press 'q' to exit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape
            
            # Map landmarks to pixel coordinates
            l_pts = [(int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)) for i in L_EYE]
            r_pts = [(int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)) for i in R_EYE]

            avg_ear = (calculate_ear(l_pts) + calculate_ear(r_pts)) / 2.0

            # Alert Logic
            if avg_ear < EAR_THRESHOLD:
                frame_counter += 1
                if frame_counter >= CONSECUTIVE_FRAMES:
                    cv2.putText(frame, "DROWSINESS ALERT!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
                    if alarm_sound and not alarm_on:
                        alarm_sound.play(-1)
                        alarm_on = True
            else:
                frame_counter = 0
                if alarm_on:
                    alarm_sound.stop()
                    alarm_on = False

            cv2.putText(frame, f"EAR: {avg_ear:.2f}", (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            mp_drawing.draw_landmarks(
    frame,
    face_landmarks,
    mp_face_mesh.FACEMESH_CONTOURS,
    None,
    mp_drawing_styles.get_default_face_mesh_contours_style()
)

    cv2.imshow('Drowsiness Detector', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()