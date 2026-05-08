from ultralytics import YOLO


def main():
    model = YOLO("yolov8n-seg.pt")

    print("Memulai training...")

    model.train(
        data="dataset4/data.yaml",
        epochs=10,
        batch=2,
        imgsz=320,
        device="cpu",
        project="runs",
        name="package_seg",
        save=True,
        save_period=5,
        plots=True,
        exist_ok=True,
        workers=0,
        patience=3,
    )

    print("Training selesai. Model terbaik disimpan di: runs/package_seg/weights/best.pt")


if __name__ == '__main__':
    main()
