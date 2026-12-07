import cv2
import numpy as np

#zakres koloru żółtego w przestrzeni barw HSV
DOLNY_KOLOR = np.array([22, 80, 80])
GORNY_KOLOR = np.array([36, 255, 255])

#minimalna liczba pikseli konturu, żeby odrzucić drobne szumy
MIN_POWIERZCHNIA = 150


def znajdz_marker(frame, podglad_maski=False):
    #lekkie rozmycie Gaussa wygładza szum z kamerki przed analizą kolorów
    rozmyty = cv2.GaussianBlur(frame, (11, 11), 0)

    #przejście z BGR na HSV, gdzie łatwiej wyizolować konkretny kolor
    hsv = cv2.cvtColor(rozmyty, cv2.COLOR_BGR2HSV)

    #maska binarna: biel oznacza piksele mieszczące się w zakresie HSV
    maska = cv2.inRange(hsv, DOLNY_KOLOR, GORNY_KOLOR)

    #erozja – usuwanie drobnych kropek w tle; dylatacja – domykanie przerw w obiekcie
    maska = cv2.erode(maska, None, iterations=2)
    maska = cv2.dilate(maska, None, iterations=2)

    #wyszukiwanie zewnętrznych konturów na masce
    kontury, _ = cv2.findContours(maska.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    podglad = maska if podglad_maski else None

    if not kontury:
        return None, podglad    #brak obiektu w zadanym kolorze

    #największy kontur – założenie, że to marker, a nie drobny odblask
    najwiekszy = max(kontury, key=cv2.contourArea)
    if cv2.contourArea(najwiekszy) < MIN_POWIERZCHNIA:
        return None, podglad    #zbyt mała powierzchnia obiektu

    #momenty obrazu do wyznaczenia środka ciężkości konturu
    momenty = cv2.moments(najwiekszy)
    if momenty["m00"] == 0:
        return None, podglad

    cx = int(momenty["m10"] / momenty["m00"])   #współrzędna X środka markera
    cy = int(momenty["m01"] / momenty["m00"])   #współrzędna Y środka markera

    return (cx, cy), podglad


cap = cv2.VideoCapture(0)   #kamera
warstwa_rysunku = None      #osobna warstwa na linie, aby nie znikały między klatkami
poprzedni_punkt = None      #ostatnia pozycja markera do rysowania ciągłego odcinka

while cap.isOpened():
    ret, frame = cap.read()     #odczyt pojedynczej klatki z kamery
    if not ret:
        break       #koniec pętli przy braku obrazu z kamery

    frame = cv2.flip(frame, 1)    #lustrzane odbicie w poziomie

    #inicjalizacja pustej warstwy rysunku o wymiarach klatki
    if warstwa_rysunku is None:
        warstwa_rysunku = np.zeros_like(frame)

    punkt, maska = znajdz_marker(frame, podglad_maski=True)    #wykrycie pozycji markera
    podglad_klatki = frame.copy()       #kopia klatki pod wskaźnik pozycji

    if punkt is not None:
        #zielony wskaźnik na aktualnej pozycji markera
        cv2.circle(podglad_klatki, punkt, 8, (0, 255, 0), -1)

        if poprzedni_punkt is not None:
            #czerwona linia łącząca poprzedni i bieżący punkt (grubość 8 px)
            cv2.line(warstwa_rysunku, poprzedni_punkt, punkt, (0, 0, 255), 8)
        poprzedni_punkt = punkt    #aktualizacja ostatniego punktu
    else:
        poprzedni_punkt = None    #przerwanie ciągłości linii przy braku markera

    #nałożenie warstwy rysunku na obraz z kamery
    obraz_koncowy = cv2.addWeighted(podglad_klatki, 1.0, warstwa_rysunku, 1.0, 0)

    cv2.imshow("img", obraz_koncowy)

    if maska is not None:
        cv2.imshow("maska_hsv", maska)  #okno podglądu maski HSV

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):    #klawisz q - wyjście z programu
        break
    elif key == ord("c"):   #klawisz c - czyszczenie rysunku
        warstwa_rysunku[:] = 0  #reset poprzedniego punktu po wyczyszczeniu

cap.release()
cv2.destroyAllWindows()