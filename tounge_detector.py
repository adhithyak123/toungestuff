import cv2
import mediapipe as mp

#images loading
normal_img = cv2.imread('normal_apple.jpeg')
tongue_img = cv2.imread('freaky_apple.jpeg')

# check if they loaded
if normal_img is None:
    print("ERROR: Could not load normal_apple.jpeg")
if tongue_img is None:
    print("ERROR: Could not load freaky_apple.jpeg")

# this is the mediapipe face thing, checks if its 1 face, looks at mouth and the confidnce of aface
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.8  
)

cap = cv2.VideoCapture(0)#loads webcam
print("Press 'q' to quit")

def calculate_mouth_ratio(landmarks, frame_shape):
    h, w = frame_shape[:2]
    
    upper_lip = landmarks[13]
    lower_lip = landmarks[14]
    left_corner = landmarks[61]
    right_corner = landmarks[291]
    
    vertical_dist = abs(upper_lip.y - lower_lip.y) * h
    horizontal_dist = abs(right_corner.x - left_corner.x) * w
    
    if horizontal_dist > 20:
        ratio = vertical_dist / horizontal_dist
    else:
        ratio = 0
    
    return ratio

while True:
    success, frame = cap.read()
    
    if not success:
        break
    
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    
    tongue_detected = False
    
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            mouth_ratio = calculate_mouth_ratio(
                face_landmarks.landmark, 
                frame.shape
            )
            
            threshold = 0.25
            
            if mouth_ratio > threshold:
                tongue_detected = True
            
            
    
    
    # Show webcam
    cv2.imshow('Webcam', frame)
    
    # Display the appropriate image in second window
    if tongue_detected:
        if tongue_img is not None:
            cv2.imshow('Status Image', tongue_img)
    else:
        if normal_img is not None:
            cv2.imshow('Status Image', normal_img)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()