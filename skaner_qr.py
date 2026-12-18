import cv2
from pyzbar.pyzbar import decode


def skaner_kodow():
  cap = cv2.VideoCapture(0) #kamera

  if not cap.isOpened():
    print("Nie udalo sie otworzyc kamery.")
    return

  ostatnie_kody = set()

  while True:
    ret, frame = cap.read()
    if not ret:
      break

    frame = cv2.flip(frame, 1)

    # decode() wykrywa kody kreskowe i QR w klatce
    wykryte = decode(frame)
    aktualne_kody = set()

    for kod in wykryte:
      dane = kod.data.decode("utf-8", errors="replace")
      typ = kod.type
      x, y, w, h = kod.rect

      # Prostokąt wokół kodu kreskowego / QR
      cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

      # Napis nad ramką (odczytana wartość + typ kodu, np. EAN13, QRCODE)
      podpis = f"{dane} ({typ})"
      cv2.putText(
          frame,
          podpis,
          (x, max(25, y - 10)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.65,
          (0, 255, 0),
          2,
      )

      klucz = (typ, dane)
      aktualne_kody.add(klucz)
      if klucz not in ostatnie_kody:
        print(f"Wykryto [{typ}]: {dane}")

    ostatnie_kody = aktualne_kody

    cv2.imshow("Skaner kodow kreskowych i QR", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):     #klawisz q - wyjście z programu
      break

  cap.release()
  cv2.destroyAllWindows()

if __name__ == "__main__":
  skaner_kodow()