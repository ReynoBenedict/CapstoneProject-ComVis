import os
from ultralytics import YOLO


def main():
    model_path = "runs/package_seg/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"Model tidak ditemukan di {model_path}. Jalankan train.py terlebih dahulu.")
        return

    model = YOLO(model_path)

    test_dir = "dataset4/train/images"
    output_dir = "prediction_outputs"
    os.makedirs(output_dir, exist_ok=True)

    try:
        images = [
            os.path.join(test_dir, f)
            for f in os.listdir(test_dir)
            if f.endswith(('.jpg', '.png', '.jpeg'))
        ][:5]
    except FileNotFoundError:
        print(f"Folder tidak ditemukan: {test_dir}")
        return

    if not images:
        print("Tidak ada gambar ditemukan di folder test.")
        return

    for img_path in images:
        print(f"\nPrediksi pada: {img_path}")

        results = model.predict(source=img_path, save=False, conf=0.5, device="cpu")
        result = results[0]

        count = len(result.boxes)
        print(f"Terdeteksi {count} objek di {os.path.basename(img_path)}")

        saved_path = os.path.join(output_dir, f"pred_{os.path.basename(img_path)}")
        result.save(filename=saved_path)
        print(f"Disimpan ke: {saved_path}")


if __name__ == '__main__':
    main()
