import cv2
import os
import sys
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont
import numpy as np

IMG_SIZE = (64, 64)

# Путь к шрифту для русского текста
FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
FONT_PATH = next((path for path in FONT_CANDIDATES if os.path.exists(path)), None)

# Маппинг русских букв в латиницу (для имён папок)
RUS_TO_LATIN = {
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D",
    "Е": "E", "Ё": "E", "Ж": "ZH", "З": "Z", "И": "I",
    "Й": "IK", "К": "K", "Л": "L", "М": "M", "Н": "N",
    "О": "O", "П": "P", "Р": "R", "С": "C", "Т": "T",
    "У": "Y", "Ф": "F", "Х": "X", "Ц": "TS", "Ч": "CH",
    "Ш": "SH", "Щ": "SH", "Ъ": "MZ", "Ы": "IE", "Ь": "MZ",
    "Э": "EE", "Ю": "U", "Я": "YA"
}


def draw_text_pillow(frame_bgr, text, pos, font_size, color_bgr):
    """Рисование русского текста через Pillow"""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img_pil)

    try:
        if FONT_PATH is None:
            raise IOError("Font file not found")
        font = ImageFont.truetype(FONT_PATH, font_size)
    except IOError:
        font = ImageFont.load_default()

    x, y = pos
    b, g, r = color_bgr
    color_rgb = (r, g, b)

    draw.text((x, y), text, font=font, fill=color_rgb)

    frame_rgb = np.array(img_pil)
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    return frame_bgr


def create_class_folder(base_dir, class_name):
    """Создание папки для класса"""
    class_dir = os.path.join(base_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)
    return class_dir


def normalize_landmarks(landmarks):
    """Нормализует landmarks относительно запястья и масштаба ладони."""
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (21, 3):
        raise ValueError("Ожидался массив landmarks формы (21, 3)")

    normalized = points.copy()
    normalized -= normalized[0]

    scale = np.linalg.norm(normalized[9])
    if scale > 1e-6:
        normalized /= scale

    return normalized.reshape(-1)


def detect_hand_improved(frame):
    """
    УЛУЧШЕННАЯ детекция руки через цвет кожи
    Более строгие параметры для уменьшения ложных срабатываний
    Возвращает (x, y, w, h) или None
    """
    # Конвертируем в YCrCb (лучше для детекции кожи)
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)

    # Более строгий диапазон цвета кожи
    lower_skin = np.array([0, 135, 85], dtype=np.uint8)
    upper_skin = np.array([255, 170, 120], dtype=np.uint8)

    # Создаём маску
    mask = cv2.inRange(ycrcb, lower_skin, upper_skin)

    # Морфологические операции для уменьшения шума
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    # Находим контуры
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Находим самый большой контур
    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)

    # УВЕЛИЧЕНА минимальная площадь для фильтрации шума
    if area < 15000:  # было 5000
        return None

    # Проверяем компактность контура (отношение площади к периметру)
    perimeter = cv2.arcLength(largest_contour, True)
    if perimeter == 0:
        return None

    compactness = 4 * np.pi * area / (perimeter * perimeter)

    # Рука обычно имеет compactness от 0.2 до 0.8
    if compactness < 0.15 or compactness > 0.9:
        return None

    # Получаем bounding box
    x, y, w, h = cv2.boundingRect(largest_contour)

    # Проверяем соотношение сторон (рука не должна быть слишком вытянутой)
    aspect_ratio = float(w) / h if h > 0 else 0
    if aspect_ratio < 0.3 or aspect_ratio > 3.0:
        return None

    # Добавляем padding
    padding = 40
    h_frame, w_frame = frame.shape[:2]

    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(w_frame - x, w + 2 * padding)
    h = min(h_frame - y, h + 2 * padding)

    return (x, y, w, h)


def download_mediapipe_model():
    """
    Скачивание модели MediaPipe с отключением проверки SSL
    """
    model_path = 'hand_landmarker.task'

    if os.path.exists(model_path):
        print("✓ Модель MediaPipe уже скачана")
        return model_path

    try:
        import urllib.request
        import ssl

        # Отключаем проверку SSL сертификата (для macOS)
        ssl._create_default_https_context = ssl._create_unverified_context

        print("Скачивание модели MediaPipe (это может занять минуту)...")
        url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'

        urllib.request.urlretrieve(url, model_path)
        print("✓ Модель скачана успешно")
        return model_path

    except Exception as e:
        print(f"⚠ Ошибка скачивания модели: {e}")
        return None


class MediaPipeHandDetector:
    """
    Обёртка для MediaPipe Hand Landmarker
    """

    def __init__(self):
        self.detector = None
        self.setup_detector()

    def setup_detector(self):
        """Настройка детектора"""
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            # Скачиваем модель с обработкой SSL
            model_path = download_mediapipe_model()

            if model_path is None or not os.path.exists(model_path):
                print("⚠ Модель не найдена, используется упрощённая детекция")
                return

            # Настройка детектора
            base_options = python.BaseOptions(model_asset_path=model_path)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=1,
                min_hand_detection_confidence=0.6,  # Повышена точность
                min_hand_presence_confidence=0.6,
                min_tracking_confidence=0.6
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
            self.mp = mp
            print("✓ MediaPipe Hand Detector активирован")

        except Exception as e:
            print(f"⚠ Ошибка инициализации MediaPipe: {e}")
            self.detector = None

    def detect(self, frame):
        """
        Детекция руки
        Возвращает (x, y, w, h) или None
        """
        detection = self.detect_with_landmarks(frame)
        if detection is None:
            return None

        return detection["bbox"]

    def detect_with_landmarks(self, frame):
        """Возвращает bbox и landmarks первой обнаруженной руки."""
        if self.detector is None or self.mp is None:
            return None

        try:
            # Конвертируем в RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Создаём MediaPipe Image
            mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=frame_rgb)

            # Детекция
            result = self.detector.detect(mp_image)

            if not result.hand_landmarks:
                return None

            # Получаем landmarks первой руки
            hand_landmarks = result.hand_landmarks[0]
            landmarks_array = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks],
                dtype=np.float32
            )

            # Вычисляем bounding box
            h, w = frame.shape[:2]

            x_coords = [lm.x * w for lm in hand_landmarks]
            y_coords = [lm.y * h for lm in hand_landmarks]

            x_min = int(min(x_coords))
            x_max = int(max(x_coords))
            y_min = int(min(y_coords))
            y_max = int(max(y_coords))

            # Добавляем padding
            padding = 40
            x_min = max(0, x_min - padding)
            y_min = max(0, y_min - padding)
            x_max = min(w, x_max + padding)
            y_max = min(h, y_max + padding)

            return {
                "bbox": (x_min, y_min, x_max - x_min, y_max - y_min),
                "landmarks": landmarks_array,
                "normalized": normalize_landmarks(landmarks_array)
            }

        except Exception as e:
            return None

    def draw_landmarks(self, frame, bbox):
        """Рисование точек руки (упрощённо - 4 угла)"""
        if bbox:
            x, y, w, h = bbox
            # Рисуем точки по углам
            cv2.circle(frame, (x, y), 8, (255, 0, 0), -1)
            cv2.circle(frame, (x + w, y), 8, (255, 0, 0), -1)
            cv2.circle(frame, (x, y + h), 8, (255, 0, 0), -1)
            cv2.circle(frame, (x + w, y + h), 8, (255, 0, 0), -1)
            # Центр
            cv2.circle(frame, (x + w // 2, y + h // 2), 8, (0, 0, 255), -1)


def main():
    base_dir = "raw_dataset"
    os.makedirs(base_dir, exist_ok=True)

    # Получаем букву из аргументов командной строки
    if len(sys.argv) > 1:
        rus_letter = sys.argv[1].upper()
    else:
        rus_letter = input("Введите русскую букву: ").strip().upper()

    class_name = RUS_TO_LATIN.get(rus_letter, rus_letter)

    if not class_name:
        print("Пустое имя класса. Выход.")
        return

    class_dir = create_class_folder(base_dir, class_name)
    print(f"\nРежим создания датасета для буквы '{rus_letter}' (класс '{class_name}')")
    print(f"Изображения будут сохраняться в: {class_dir}\n")

    # Инициализация детектора
    print("Инициализация детектора руки...")
    detector = None
    try:
        detector = MediaPipeHandDetector()
        use_mediapipe = detector.detector is not None
    except:
        use_mediapipe = False

    if not use_mediapipe:
        print("⚠ MediaPipe недоступен, используется улучшенная детекция по цвету\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Не удалось открыть камеру")
        return

    print("=" * 60)
    print("УПРАВЛЕНИЕ:")
    print(f"  ПРОБЕЛ  - сохранить кадр для буквы '{rus_letter}'")
    print("  q       - завершить и выйти")
    print("\nПОКАЖИТЕ РУКУ В КАДРЕ - программа автоматически её найдёт!")
    print("=" * 60 + "\n")

    saved_count = 0
    target_count = 100

    window_title = f"Dataset Creation - Letter {class_name}"

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Не удалось получить кадр с камеры")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Детекция руки
        if use_mediapipe and detector is not None:
            hand_bbox = detector.detect(frame)
        else:
            hand_bbox = detect_hand_improved(frame)

        hand_detected = hand_bbox is not None

        # Если рука обнаружена, рисуем bbox
        if hand_detected and hand_bbox is not None:
            x, y, w_box, h_box = hand_bbox
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 3)

            if use_mediapipe and detector is not None:
                detector.draw_landmarks(frame, hand_bbox)

        # Черная полоса сверху
        cv2.rectangle(frame, (0, 0), (w, 180), (0, 0, 0), -1)

        # Информация
        text1 = f"Буква: {rus_letter}"
        text2 = f"Сохранено: {saved_count} / {target_count}"

        # Статус детекции
        if hand_detected:
            text_status = "✓ Рука обнаружена"
            status_color = (0, 255, 0)
        else:
            text_status = "⚠ Покажите руку в кадре"
            status_color = (0, 165, 255)

        frame = draw_text_pillow(frame, text1, (20, 20), 36, (0, 255, 0))
        frame = draw_text_pillow(frame, text2, (20, 65), 30, (255, 255, 0))
        frame = draw_text_pillow(frame, text_status, (20, 110), 26, status_color)

        # Прогресс-бар
        progress = min(saved_count / target_count, 1.0)
        bar_width = w - 40
        bar_filled = int(bar_width * progress)

        cv2.rectangle(frame, (20, 150), (20 + bar_width, 170), (50, 50, 50), -1)
        if bar_filled > 0:
            cv2.rectangle(frame, (20, 150), (20 + bar_filled, 170), (0, 255, 0), -1)
        cv2.rectangle(frame, (20, 150), (20 + bar_width, 170), (255, 255, 255), 2)

        # Черная полоса снизу
        bar_height = 60
        cv2.rectangle(frame, (0, h - bar_height), (w, h), (0, 0, 0), -1)

        text3 = "ПРОБЕЛ: сохранить | Q: завершить"
        frame = draw_text_pillow(frame, text3, (20, h - bar_height + 15), 24, (255, 255, 255))

        cv2.imshow(window_title, frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):  # ПРОБЕЛ - сохранить кадр
            if hand_detected and hand_bbox is not None:
                x, y, w_box, h_box = hand_bbox

                # Вырезаем область руки
                roi = frame[y:y + h_box, x:x + w_box]

                if roi.size > 0:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    filename = f"{class_name}_{timestamp}.jpg"
                    filepath = os.path.join(class_dir, filename)

                    # Сохраняем изображение
                    cv2.imwrite(filepath, roi)
                    saved_count += 1

                    print(f"[{saved_count}/{target_count}] Сохранено: {filename} (размер: {w_box}x{h_box})")

                    # Визуальная обратная связь - жёлтая рамка
                    cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 255), 5)
                    cv2.imshow(window_title, frame)
                    cv2.waitKey(100)
                else:
                    print("⚠ Ошибка: область руки пуста")
            else:
                print("⚠ Рука не обнаружена! Покажите руку в кадре.")

        elif key == ord('q'):  # Q - выход
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 60)
    print(f"Съёмка для буквы '{rus_letter}' завершена!")
    print(f"Всего сохранено: {saved_count} изображений")
    print(f"Путь к датасету: {os.path.abspath(class_dir)}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()