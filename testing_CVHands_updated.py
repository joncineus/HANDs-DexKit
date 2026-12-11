import cv2
import mediapipe as mp
from mediapipe.tasks import python
import numpy as np

# Find another way of other mapping landmarks of the hand, or be on top of
# using mediapipe and look the specific APIs or libraries that are depreciated

# Figure out the latency issue with using computer vision, and research that 
# Maybe after that see if the magnetometer works better to articulate the robotic hand
# So, let's find out

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task") #loads the handtracker model from google, goes for the base options I think
options = mp.tasks.vision.HandLandmarkerOptions(base_options=base_options, num_hands=2, min_hand_detection_confidence=0.5)
detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

mp_drawing = mp.tasks.vision.drawing_utils # this is for visualing showing the landmark coordinates
mp_hands = mp.tasks.vision.HandLandmarksConnections # Shows the handlandmarks connections 
mp_drawing_styles = mp.tasks.vision.drawing_styles # how the visualally the hand coordinates will show up


ID8_IndexTip = 8
ID5_IndexMCP = 5


# Start video capture
cap = cv2.VideoCapture(0)

# A function for drawing hand land marks onto each frame
def draw_hand_landmarks(img, hand_detection_results):
    img_copy = np.copy(img)

    for hand_landmarks in hand_detection_results.hand_landmarks:
        mp_drawing.draw_landmarks(
            img_copy,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
        )

    return img_copy



while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Convert the frame to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    h, w = frame.shape[:2]

    # Process the frame to detect hands
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector.detect(img)

    
    # Draw hand landmarks if detected
    if detection_result.hand_landmarks:

        drawn_frame = draw_hand_landmarks(img.numpy_view(), detection_result)
        for hand_idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
            ID8 = hand_landmarks[ID8_IndexTip]
            ID5 = hand_landmarks[ID5_IndexMCP]
            px2, py2 = int(ID8.x * w), int(ID8.y * h)
            px1, py1 = int(ID5.x * w), int(ID5.y * h)
            # FOR DEBUGGING AND TESTING PURPOSES ONLY
            # print(f"Point Name: {mp_hands.HandLandmark(ID5_Index).name}, Pixels (x,y): {px, py}")
            print(f"ID8(x2,y2): {px2, py2}, ID5(x1,y1): {px1, py1}")

        # convert back to cv2 BGR format, instead mediapipe RGB
        img_converted_bgr = cv2.cvtColor(drawn_frame, cv2.COLOR_RGB2BGR)
        cv2.imshow('Hand Landmarks', img_converted_bgr)

    else:
        cv2.imshow('Hand Landmarks', frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
