import cv2

cap = cv2.VideoCapture(0)  # 0 = your default webcam

while True:
    ret, frame = cap.read()  # grab one frame
    
    cv2.imshow("Feed", frame)  # display it
    
    if cv2.waitKey(1) & 0xFF == ord('q'):  # press q to quit
        break

cap.release()
cv2.destroyAllWindows()