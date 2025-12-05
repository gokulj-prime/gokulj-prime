import cv2
import datetime
import os

# Create folder to save images
if not os.path.exists("captured_images"):
    os.makedirs("captured_images")

# Start webcam
cap = cv2.VideoCapture(0)

# Read first frame
ret, frame1 = cap.read()
ret, frame2 = cap.read()

print("Motion Detection Started...")

while cap.isOpened():
    diff = cv2.absdiff(frame1, frame2)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
    dilated = cv2.dilate(thresh, None, iterations=3)
    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        if cv2.contourArea(contour) < 2000:
            continue

        # Motion detected!
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"captured_images/person_{timestamp}.jpg"
        cv2.imwrite(filename, frame1)
        print(f"[INFO] Motion detected → Image saved: {filename}")

    frame1 = frame2
    ret, frame2 = cap.read()

    if not ret:
        break

cap.release()
cv2.destroyAllWindows()
