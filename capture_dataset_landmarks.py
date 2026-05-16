import os
import sys
from datetime import datetime

import cv2
import numpy as np

from capture_dataset_auto import (
    MediaPipeHandDetector,
    RUS_TO_LATIN,
    draw_text_pillow,
)


SEQUENCE_LENGTH = 30
TARGET_SEQUENCES = 60
BASE_DIR = "raw_dataset_landmarks"


def create_class_folder(base_dir, class_name):
    class_dir = os.path.join(base_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)
    return class_dir


def main():
    os.makedirs(BASE_DIR, exist_ok=True)

    if len(sys.argv) > 1:
        rus_letter = sys.argv[1].strip().upper()
    else:
        rus_letter = input("Введите русскую букву: ").strip().upper()

    gesture_type = sys.argv[2].strip().lower() if len(sys.argv) > 2 else "dynamic"
    gesture_type = "dynamic" if gesture_type == "dynamic" else "static"

    class_name = RUS_TO_LATIN.get(rus_letter, rus_letter)
    if not class_name:
        print("Пустое имя класса. Выход.")
        return

    class_dir = create_class_folder(BASE_DIR, class_name)
    detector = MediaPipeHandDetector()
    if detector.detector is None:
        print("MediaPipe недоступен. Для записи последовательностей нужен landmark detector.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Не удалось открыть камеру")
        return

    print("=" * 60)
    print(f"Запись landmark-последовательностей для буквы '{rus_letter}'")
    print(f"Класс: {class_name}")
    print(f"Тип жеста: {'динамический' if gesture_type == 'dynamic' else 'статический'}")
    print(f"Длина последовательности: {SEQUENCE_LENGTH} кадров")
    print("ПРОБЕЛ - начать запись, Q - выйти")
    print("=" * 60)

    saved_count = 0
    is_recording = False
    current_sequence = []
    last_landmarks = None
    flash_frames = 0
    window_title = f"Landmark Dataset - {class_name}"

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Не удалось получить кадр с камеры")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        detection = detector.detect_with_landmarks(frame)
        hand_detected = detection is not None

        if hand_detected:
            x, y, w_box, h_box = detection["bbox"]
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 3)
            detector.draw_landmarks(frame, detection["bbox"])
            last_landmarks = detection["normalized"]

            if is_recording:
                current_sequence.append(last_landmarks.copy())
        elif is_recording:
            is_recording = False
            current_sequence = []
            print("Запись прервана: рука потеряна из кадра")

        if is_recording and len(current_sequence) >= SEQUENCE_LENGTH:
            sequence = np.asarray(current_sequence[:SEQUENCE_LENGTH], dtype=np.float32)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{gesture_type}_{class_name}_{timestamp}.npy"
            filepath = os.path.join(class_dir, filename)
            np.save(filepath, sequence)
            saved_count += 1
            current_sequence = []
            is_recording = False
            flash_frames = 6
            print(f"[{saved_count}/{TARGET_SEQUENCES}] Сохранено: {filename} {sequence.shape}")

        cv2.rectangle(frame, (0, 0), (w, 190), (0, 0, 0), -1)

        status_text = "✓ Рука обнаружена" if hand_detected else "⚠ Покажите руку в кадре"
        status_color = (0, 255, 0) if hand_detected else (0, 165, 255)
        mode_text = "Динамический" if gesture_type == "dynamic" else "Статический"

        frame = draw_text_pillow(frame, f"Буква: {rus_letter}", (20, 20), 34, (0, 255, 0))
        frame = draw_text_pillow(frame, f"Тип: {mode_text}", (20, 60), 28, (255, 255, 0))
        frame = draw_text_pillow(frame, f"Сохранено: {saved_count} / {TARGET_SEQUENCES}", (20, 95), 28, (255, 255, 255))
        frame = draw_text_pillow(frame, status_text, (20, 130), 24, status_color)

        progress = len(current_sequence) / SEQUENCE_LENGTH if is_recording else 0.0
        bar_width = w - 40
        filled_width = int(bar_width * progress)
        cv2.rectangle(frame, (20, 165), (20 + bar_width, 185), (50, 50, 50), -1)
        if filled_width > 0:
            cv2.rectangle(frame, (20, 165), (20 + filled_width, 185), (0, 255, 255), -1)
        cv2.rectangle(frame, (20, 165), (20 + bar_width, 185), (255, 255, 255), 2)

        cv2.rectangle(frame, (0, h - 60), (w, h), (0, 0, 0), -1)
        help_text = "ПРОБЕЛ: запись последовательности | Q: выход"
        frame = draw_text_pillow(frame, help_text, (20, h - 45), 22, (255, 255, 255))

        if is_recording:
            remaining = SEQUENCE_LENGTH - len(current_sequence)
            frame = draw_text_pillow(frame, f"Идёт запись: осталось {remaining} кадров", (20, h - 95), 26, (0, 255, 255))
        else:
            prompt = "Нажмите ПРОБЕЛ и выполните жест" if gesture_type == "dynamic" else "Нажмите ПРОБЕЛ и удерживайте жест"
            frame = draw_text_pillow(frame, prompt, (20, h - 95), 26, (200, 200, 200))

        if flash_frames > 0:
            cv2.rectangle(frame, (0, 0), (w, h), (0, 255, 255), 8)
            flash_frames -= 1

        cv2.imshow(window_title, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            if hand_detected:
                is_recording = True
                current_sequence = []
                print("Начата запись последовательности")
            else:
                print("Рука не обнаружена. Начать запись нельзя.")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n" + "=" * 60)
    print(f"Запись для буквы '{rus_letter}' завершена")
    print(f"Сохранено последовательностей: {saved_count}")
    print(f"Путь: {os.path.abspath(class_dir)}")
    print("=" * 60)


if __name__ == "__main__":
    main()