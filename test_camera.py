import cv2
import os
from ultralytics import YOLO


def main():
    model_path = "runs/package_seg/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"Model tidak ditemukan di {model_path}. Jalankan train.py terlebih dahulu.")
        return

    model = YOLO(model_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Kamera tidak dapat dibuka.")
        return

    print("Webcam aktif. Tekan 'q' untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Tidak dapat membaca frame dari kamera.")
            break

        results = model.predict(source=frame, show=False, conf=0.5, device=0)
        annotated_frame = results[0].plot()

        count = len(results[0].boxes)
        cv2.putText(
            annotated_frame,
            f"Part Terdeteksi: {count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Sistem Verifikasi Part", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Kamera ditutup.")


if __name__ == '__main__':
    main()
