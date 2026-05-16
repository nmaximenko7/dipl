import os
import random
import shutil


RAW_DIR = "raw_dataset_landmarks"
OUT_DIR = "rsl_landmark_dataset"
TRAIN_RATIO = 0.8


def split_class(class_name):
    src_dir = os.path.join(RAW_DIR, class_name)
    train_dir = os.path.join(OUT_DIR, "train", class_name)
    test_dir = os.path.join(OUT_DIR, "test", class_name)

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    files = [
        file_name for file_name in os.listdir(src_dir)
        if file_name.endswith(".npy") and os.path.isfile(os.path.join(src_dir, file_name))
    ]

    if not files:
        print(f"[{class_name}] Нет .npy файлов, пропускаем.")
        return

    random.shuffle(files)
    total_files = len(files)
    train_count = int(total_files * TRAIN_RATIO)
    train_files = files[:train_count]
    test_files = files[train_count:]

    print(f"[{class_name}] Всего: {total_files}, train: {len(train_files)}, test: {len(test_files)}")

    for file_name in train_files:
        shutil.copy2(os.path.join(src_dir, file_name), os.path.join(train_dir, file_name))

    for file_name in test_files:
        shutil.copy2(os.path.join(src_dir, file_name), os.path.join(test_dir, file_name))


def main():
    if not os.path.exists(RAW_DIR):
        print(f"Папка {RAW_DIR} не найдена. Сначала запустите capture_dataset_landmarks.py")
        return

    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)

    class_names = [
        directory for directory in os.listdir(RAW_DIR)
        if os.path.isdir(os.path.join(RAW_DIR, directory))
    ]

    if not class_names:
        print(f"В папке {RAW_DIR} нет ни одного класса.")
        return

    print("Найдены классы:", class_names)
    for class_name in class_names:
        split_class(class_name)

    print("Разделение landmark-датасета завершено.")
    print(f"Структура данных создана в папке {OUT_DIR}")


if __name__ == "__main__":
    main()