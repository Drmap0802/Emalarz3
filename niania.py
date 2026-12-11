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
    kontury, _ = cv2.findContours(dyla, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    for contour in kontury:
        (x, y, w, h) = cv2.boundingRect(contour)

        if cv2.contourArea(contour) < 900:
            continue
        cv2.rectangle(frame1, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame1, "Status: {}".format('Movement'), (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 3)
        # cv2.drawContours(frame1, contours, -1, (0, 255, 0), 2)

    image = cv2.resize(frame1, (1280, 720))
    cv2.imshow("feed", frame1)
    frame1 = frame2
    ret, frame2 = cap.read()

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cv2.destroyAllWindows()
cap.release()

