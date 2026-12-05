import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python


base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = mp.tasks.vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
# 3 powyrzsze to w skrócie implementacja modelu, a przynajmniej tyle wytłumaczył hindus z poradnika.

mp_drawing = mp.tasks.vision.drawing_utils
mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing_styles = mp.tasks.vision.drawing_styles


def punkty_dloni(img, rezultat):
    img_kopia = np.copy(img)

    for hand_landmarks in rezultat.hand_landmarks:
        mp_drawing.draw_landmarks(
            img_kopia,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style()
        )

    return img_kopia

def detecthand(obraz):
    rgb = cv2.cvtColor(obraz, cv2.COLOR_BGR2RGB) #Przerobienie obrazu na rgb bo to zakceptuje mediapipes
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    rezultat = detector.detect(img)
    drawn_image = punkty_dloni(obraz, rezultat)

    return rezultat, drawn_image

def pobierz_czubek_wskazujacego(rezultat, szerokosc, wysokosc):

    if not rezultat.hand_landmarks:
        return None

    dlon = rezultat.hand_landmarks[0]
    czubek = dlon[8]

    x = int(czubek.x * szerokosc)
    y = int(czubek.y * wysokosc)
    x = max(0, min(szerokosc - 1, x))
    y = max(0, min(wysokosc - 1, y))

    return (x, y)



cap = cv2.VideoCapture(0)
warstwa_rysunku = None
poprzedni_punkt = None

while cap.isOpened():
    ret, frame = cap.read() #Stwierdzenie czy są dane z read() czyt. czy przechwytywane jest video

    if ret:
        frame = cv2.flip(frame, 1)
        img = detecthand(frame)

        wysokosc, szerokosc = frame.shape[:2]

        if warstwa_rysunku is None:
            warstwa_rysunku = np.zeros_like(frame)

        rezultat, img = detecthand(frame)
        punkt = pobierz_czubek_wskazujacego(rezultat, szerokosc, wysokosc)

        if punkt is not None:
            cv2.circle(img, punkt, 8, (0, 255, 0), -1)

            if poprzedni_punkt is not None:
                cv2.line(warstwa_rysunku, poprzedni_punkt, punkt,(0, 0, 255),8)
            poprzedni_punkt = punkt
        else:
            poprzedni_punkt = None

        obraz_koncowy = cv2.addWeighted(img, 1.0, warstwa_rysunku, 1.0,0)

        cv2.imshow("img", obraz_koncowy)


        key = cv2.waitKey(1) #sprawdzane czy kliknięte zostało q by przerwać działanie.
        if key == ord('q'):
            break
        elif key == ord('c'):
            warstwa_rysunku[:] = 0
    else:
        break

cap.release()
cv2.destroyAllWindows()
detector.close()