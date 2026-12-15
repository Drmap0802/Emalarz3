import cv2
import numpy as np

cap = cv2.VideoCapture(0)   #kamera

ret, frame1 = cap.read()    #pobranie pierwszej klatki odniesienia
frame1 = cv2.flip(frame1, 1)    #i odbicie jej poziomo

ret, frame2 = cap.read()    #pobranie drugiej klatki (aktualnej)
frame2 = cv2.flip(frame2, 1)    #i odbicie jej poziomo

while cap.isOpened():

    roznica = cv2.absdiff(frame1, frame2)   #liczenie bezwzględnej różnicy między dwiema klatkami

    szar = cv2.cvtColor(roznica, cv2.COLOR_BGR2GRAY)    #zamiana obrazu różnicy na skalę szarości

    blur = cv2.GaussianBlur(szar, (5, 5), 0)    #lekkie rozmazanie obrazu filtrem Gaussa, żeby wygładzić drobne szumy z kamery

    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY) #progowanie: różnice >= 20 stają się białe (255 = ruch), reszta czarna (0)

    dyla = cv2.dilate(thresh, None, iterations=3)   #dylatacja (3 razy) „nadmuchuje” białe obszary, łącząc rozbite fragmenty ruchu

    kontury, _ = cv2.findContours(dyla, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE) #szukanie konturów (obrysów) wykrytych białych plam ruchu

    for contour in kontury:
        (x, y, w, h) = cv2.boundingRect(contour)    #wyznacza prostokąt ograniczający kontur

        if cv2.contourArea(contour) < 900:  #odrzucanie małych konturów (< 900 px²) jako szum/drobne drgnięcia
            continue

        cv2.rectangle(frame1, (x, y), (x + w, y + h), (0, 255, 0), 2)   #rysowanie zielonego prostokąta wokół wykrytego ruchu na klatce frame1

    cv2.imshow("feed", frame1)

    frame1 = frame2 #przesunięcie klatki: bieżąca frame2 staje się nową klatką odniesienia frame1

    ret, frame2 = cap.read()    #wczytanie kolejnej świeżej klatki z kamery jako frame2
    frame2 = cv2.flip(frame2, 1)    #i odbicie jej poziomo

    key = cv2.waitKey(1)
    if key == ord('q'): #klawisz 'q' - wyjście z programu
        break

cv2.destroyAllWindows()
cap.release()

