print("hi")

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
    #Powyższy kod z tego co łapie to przerzucenie na skrajne wartości i wyszukiwanie zmian między nimi.



    cv2.imshow('frame', frame)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cv2.destroyAllWindows()
cap.release()

