import os
from ultralytics import YOLO


def main():
    model_path = "runs/package_seg/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"Model tidak ditemukan di {model_path}. Jalankan train.py terlebih dahulu.")
        return

    model = YOLO(model_path)

    print("Memulai evaluasi model...")

    metrics = model.val(
        data="dataset4/data.yaml",
        split="val",
        device=0,
        project="runs",
        name="evaluate_seg",
        save_json=True,
        plots=True,
        exist_ok=True,
    )

    print("\n=== Hasil Evaluasi ===")

    if hasattr(metrics, 'seg'):
        print(f"Mask mAP50-95 : {metrics.seg.map:.4f}")
        print(f"Mask mAP50    : {metrics.seg.map50:.4f}")
        print(f"Box  mAP50-95 : {metrics.box.map:.4f}")
        print(f"Box  mAP50    : {metrics.box.map50:.4f}")
    else:
        print(f"mAP50-95 : {metrics.box.map:.4f}")
        print(f"mAP50    : {metrics.box.map50:.4f}")

    print("\nOutput evaluasi tersimpan di: runs/evaluate_seg/")


if __name__ == '__main__':
    main()
