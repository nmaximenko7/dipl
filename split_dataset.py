import os
import shutil
import random

RAW_DIR = "raw_dataset"
OUT_DIR = "rsl_dataset"
TRAIN_RATIO = 0.8  # 80% train, 20% test

def split_class(class_name):
    src_dir = os.path.join(RAW_DIR, class_name)
    train_dir = os.path.join(OUT_DIR, "train", class_name)
    test_dir  = os.path.join(OUT_DIR, "test", class_name)

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    files = [f for f in os.listdir(src_dir)
             if os.path.isfile(os.path.join(src_dir, f))]

    if not files:
        print(f"[{class_name}] Нет файлов в {src_dir}, пропускаем.")
        return

    random.shuffle(files)
    n_total = len(files)
    n_train = int(n_total * TRAIN_RATIO)

    train_files = files[:n_train]
    test_files  = files[n_train:]

    print(f"[{class_name}] Всего: {n_total}, train: {len(train_files)}, test: {len(test_files)}")

    # Копируем файлы
    for f in train_files:
        src_path = os.path.join(src_dir, f)
        dst_path = os.path.join(train_dir, f)
        shutil.copy2(src_path, dst_path)

    for f in test_files:
        src_path = os.path.join(src_dir, f)
        dst_path = os.path.join(test_dir, f)
        shutil.copy2(src_path, dst_path)

def main():
    if not os.path.exists(RAW_DIR):
        print(f"Папка {RAW_DIR} не найдена. Сначала запусти capture_dataset.py")
        return

    class_names = [d for d in os.listdir(RAW_DIR)
                   if os.path.isdir(os.path.join(RAW_DIR, d))]

    if not class_names:
        print(f"В папке {RAW_DIR} нет ни одного класса.")
        return

    print("Найдены классы:", class_names)
    for class_name in class_names:
        split_class(class_name)

    print("Разделение на train/test завершено.")
    print(f"Структура данных в папке {OUT_DIR}")

if __name__ == "__main__":
    main()