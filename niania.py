import cv2
import numpy as np

cap = cv2.VideoCapture(0)

ret, frame1 = cap.read()
ret, frame2 = cap.read()

while cap.isOpened():
    roznica = cv2.absdiff(frame1, frame2)
    szar = cv2.cvtColor(roznica, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(szar, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
    dyla = cv2.dilate(thresh, None, iterations=3)

    kontury, _ = cv2.findContours(dyla, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    for kont in kontury:
        (x, y, w, h) = cv2.boundingRect(kont)

        if cv2.contourArea(kont) < 900:
            continue
        cv2.rectangle(frame1, (x, y), (x + w, y + h), (0, 0, 199), 2)

    image = cv2.resize(frame1, (1280, 720))
    cv2.imshow("morgana", frame1)
    cv2.imshow("maska", dyla)
    frame1 = frame2
    ret, frame2 = cap.read()

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cv2.destroyAllWindows()
cap.release()

