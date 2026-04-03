import cv2
import dlib
from scipy.spatial import distance

# EAR calculation
def calculate_EAR(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# Initialize
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

cap = cv2.VideoCapture(0)

EAR_THRESHOLD = 0.25
FRAME_COUNT = 0

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector(gray)

    for face in faces:
        landmarks = predictor(gray, face)

        # Extract eye points
        left_eye = [(landmarks.part(i).x, landmarks.part(i).y) for i in range(36, 42)]
        right_eye = [(landmarks.part(i).x, landmarks.part(i).y) for i in range(42, 48)]

        left_EAR = calculate_EAR(left_eye)
        right_EAR = calculate_EAR(right_eye)

        EAR = (left_EAR + right_EAR) / 2.0

        if EAR < EAR_THRESHOLD:
            FRAME_COUNT += 1
            if FRAME_COUNT >= 20:
                cv2.putText(frame, "DROWSY!", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        else:
            FRAME_COUNT = 0

    cv2.imshow("Drowsiness Detector", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()