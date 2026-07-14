import cv2
import mediapipe as mp

# New API
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os
import math
import ctypes
import pydirectinput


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

# Lower values reduce cursor jitter; higher values make it react faster.
mouse_smoothing = 0.25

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
# Avoid adding PyDirectInput's default pause after every camera-frame input.
pydirectinput.PAUSE = 0
screen_width = ctypes.windll.user32.GetSystemMetrics(0)
screen_height = ctypes.windll.user32.GetSystemMetrics(1)

# These prevent us from repeatedly pressing a button on every camera frame.
left_button_held = False
right_button_held = False

# Smoothed thumb-tip position from the prior frame, used for relative movement.
previous_smoothed_thumb_tip = None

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

        # Use fingertips only: thumb=4, middle=12, ring=16, pinky=20.
        thumb_tip = hand[4]
        middle_tip = hand[12]
        ring_tip = hand[16]
        pinky_tip = hand[20]

        middle_pinky_distance = tip_distance(middle_tip, pinky_tip)
        ring_pinky_distance = tip_distance(ring_tip, pinky_tip)

        # Left click (shoot): middle fingertip is close to the pinky fingertip.
        left_click = middle_pinky_distance <= shoot_distance

        # Right click: ring fingertip has moved away from the pinky fingertip.
        right_click = ring_pinky_distance >= ring_pinky_separation

        # Aim with the thumb tip (landmark 4).
        tip = thumb_tip
        h, w, _ = frame.shape
        px, py = int(tip.x * w), int(tip.y * h)

        # Highlight the active aiming point clearly.
        cv2.circle(frame, (px, py), 14, (0, 215, 255), 2)
        cv2.circle(frame, (px, py), 5, (0, 215, 255), -1)
        cv2.putText(frame, "THUMB AIM", (px + 16, py - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 215, 255), 2)

        if mouse_outputs_enabled:
            # Exponential smoothing filters landmark noise before relative movement.
            if previous_smoothed_thumb_tip is None:
                smoothed_thumb_tip = (thumb_tip.x, thumb_tip.y)
            else:
                smoothed_thumb_tip = (
                    previous_smoothed_thumb_tip[0] + mouse_smoothing * (thumb_tip.x - previous_smoothed_thumb_tip[0]),
                    previous_smoothed_thumb_tip[1] + mouse_smoothing * (thumb_tip.y - previous_smoothed_thumb_tip[1]),
                )

            # Send the smoothed thumb tip's frame-to-frame change as relative movement.
            if previous_smoothed_thumb_tip is not None:
                # moveRel uses Windows SendInput input, which is accepted by
                # more DirectX games than pynput input.
                delta_x = (smoothed_thumb_tip[0] - previous_smoothed_thumb_tip[0]) * screen_width
                delta_y = (smoothed_thumb_tip[1] - previous_smoothed_thumb_tip[1]) * screen_height
                pydirectinput.moveRel(
                    int(delta_x * mouse_sensitivity),
                    int(delta_y * mouse_sensitivity),
                    _pause=False,
                )

            previous_smoothed_thumb_tip = smoothed_thumb_tip
        else:
            previous_smoothed_thumb_tip = None
    else:
        # Avoid a large jump when the hand leaves the camera and returns.
        previous_smoothed_thumb_tip = None

    # Hold each mouse button while its gesture is active, then release it once.
    if mouse_outputs_enabled:
        if left_click and not left_button_held:
            pydirectinput.mouseDown(button="left", _pause=False)
            left_button_held = True
        elif not left_click and left_button_held:
            pydirectinput.mouseUp(button="left", _pause=False)
            left_button_held = False

        if right_click and not right_button_held:
            pydirectinput.mouseDown(button="right", _pause=False)
            right_button_held = True
        elif not right_click and right_button_held:
            pydirectinput.mouseUp(button="right", _pause=False)
            right_button_held = False
    else:
        # If outputs are disabled while a gesture is held, safely release it.
        if left_button_held:
            pydirectinput.mouseUp(button="left", _pause=False)
            left_button_held = False
        if right_button_held:
            pydirectinput.mouseUp(button="right", _pause=False)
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
    cv2.putText(frame, f"smoothing: {mouse_smoothing}", (20, 185),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Feed", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
pydirectinput.mouseUp(button="left", _pause=False)
pydirectinput.mouseUp(button="right", _pause=False)
cv2.destroyAllWindows()
