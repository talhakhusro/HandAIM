import cv2
import mediapipe as mp

# New API
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os
import math
import ctypes
from pynput.mouse import Button, Controller


def tip_distance(first_tip, second_tip):
    """Distance between two MediaPipe fingertips in normalized camera coordinates."""
    return math.dist(
        (first_tip.x, first_tip.y, first_tip.z),
        (second_tip.x, second_tip.y, second_tip.z),
    )


# Increase this value if the left-click gesture is difficult to trigger.
shoot_distance = 0.25

# Ring and pinky are considered separated beyond this normalized distance.
ring_pinky_separation = 0.1

# Set this to True only when you want gestures to control the real mouse.
mouse_outputs_enabled = True

# Higher values make a smaller hand movement cover more of the screen.
mouse_sensitivity = 3

# Download the hand landmark model if not already present
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading hand landmark model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        model_path
    )
    print("Downloaded.")

# Setup
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
mouse = Controller()
screen_width = ctypes.windll.user32.GetSystemMetrics(0)
screen_height = ctypes.windll.user32.GetSystemMetrics(1)

# These prevent us from repeatedly pressing a button on every camera frame.
left_button_held = False
right_button_held = False

# Previous fingertip position, used to calculate relative movement each frame.
previous_index_tip = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Convert to MediaPipe image format
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    # Detect
    result = detector.detect(mp_image)

    # Gesture-state variables only. They do not send mouse input yet.
    left_click = False
    right_click = False

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]

        # Use fingertips only: index=8, middle=12, ring=16, pinky=20.
        index_tip = hand[8]
        middle_tip = hand[12]
        ring_tip = hand[16]
        pinky_tip = hand[20]

        middle_pinky_distance = tip_distance(middle_tip, pinky_tip)
        ring_pinky_distance = tip_distance(ring_tip, pinky_tip)

        # Left click (shoot): middle fingertip is close to the pinky fingertip.
        left_click = middle_pinky_distance <= shoot_distance

        # Right click: ring fingertip has moved away from the pinky fingertip.
        right_click = ring_pinky_distance >= ring_pinky_separation

        # Landmark 8 is still the index fingertip
        tip = index_tip
        h, w, _ = frame.shape
        px, py = int(tip.x * w), int(tip.y * h)

        # Draw dot on fingertip
        cv2.circle(frame, (px, py), 10, (0, 255, 0), -1)

        if mouse_outputs_enabled:
            # Send the index fingertip's frame-to-frame change as relative movement.
            # This is different from setting an absolute desktop cursor position.
            if previous_index_tip is not None:
                delta_x = (index_tip.x - previous_index_tip[0]) * screen_width
                delta_y = (index_tip.y - previous_index_tip[1]) * screen_height
                mouse.move(
                    int(delta_x * mouse_sensitivity),
                    int(delta_y * mouse_sensitivity),
                )

            previous_index_tip = (index_tip.x, index_tip.y)
        else:
            previous_index_tip = None
    else:
        # Avoid a large jump when the hand leaves the camera and returns.
        previous_index_tip = None

    # Hold each mouse button while its gesture is active, then release it once.
    if mouse_outputs_enabled:
        if left_click and not left_button_held:
            mouse.press(Button.left)
            left_button_held = True
        elif not left_click and left_button_held:
            mouse.release(Button.left)
            left_button_held = False

        if right_click and not right_button_held:
            mouse.press(Button.right)
            right_button_held = True
        elif not right_click and right_button_held:
            mouse.release(Button.right)
            right_button_held = False
    else:
        # If outputs are disabled while a gesture is held, safely release it.
        if left_button_held:
            mouse.release(Button.left)
            left_button_held = False
        if right_button_held:
            mouse.release(Button.right)
            right_button_held = False

    cv2.putText(frame, f"left_click: {left_click}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"right_click: {right_click}", (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"shoot_distance: {shoot_distance}", (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"mouse outputs: {mouse_outputs_enabled}", (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"sensitivity: {mouse_sensitivity}", (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Feed", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
mouse.release(Button.left)
mouse.release(Button.right)
cv2.destroyAllWindows()
