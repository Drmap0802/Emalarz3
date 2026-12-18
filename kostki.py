import cv2
import numpy as np

cap = cv2.VideoCapture(0)

MIN_AREA = 30
MAX_AREA = 1500
MIN_CIRC = 0.75

def detect(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 51, 10)
    cnts = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]

    dots = []
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if not (MIN_AREA < area < MAX_AREA) or perimeter == 0:
            continue
        circularity = 4 * np.pi * area / perimeter ** 2
        if circularity > MIN_CIRC:
            dots.append(cnt)

    return len(dots), mask, dots

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    count, mask, dots = detect(frame)
    cv2.drawContours(frame, dots, -1, (0, 255, 0), 2)
    cv2.putText(frame, f"Kropki: {count}", (10, 30),
                cv2.FONT_ITALIC, 1, (0, 0, 255), 3)

    cv2.imshow("feed", cv2.resize(frame, (1280, 720)))
    cv2.imshow("maska", mask)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()