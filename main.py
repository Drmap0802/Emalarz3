import cv2
import mediapipe as mp
from mediapipe.tasks import python

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = mp.tasks.vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
# 3 powyrzsze to w skrócie implementacja modelu, a przynajmniej tyle wytłumaczył hindus z poradnika.

def detecthand(obraz):
    rgb = cv2.cvtColor(obraz, cv2.COLOR_BGR2RGB) #Przerobienie obrazu na rgb bo to zakceptuje mediapipes
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    rezultat = detector.detect(img)


cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read() #Stwierdzenie czy są dane z read() czyt. czy przechwytywane jest video

    if ret:
        img = detecthand(frame)
        cv2.imshow("img", img)

        key = cv2.waitKey(1) #sprawdzane czy kliknięte zostało q by przerwać działanie.
        if key == ord('q'):
            break
    else:
        break

cap.release()
cv2.destroyAllWindows()