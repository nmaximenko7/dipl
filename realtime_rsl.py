import cv2
import numpy as np
from tensorflow.keras.models import load_model
import json
from PIL import Image, ImageDraw, ImageFont
import os
from collections import deque

from sequence_model_utils import prepare_sequence_features

# ============================================================================
# КОНФИГУРАЦИЯ
# ============================================================================
MODEL_PATH = "models/rsl_cnn.h5"
CLASS_INDICES_PATH = "models/class_indices.json"
SEQUENCE_MODEL_PATH = "models/rsl_gru.h5"
SEQUENCE_CLASS_INDICES_PATH = "models/class_indices_gru.json"
SEQUENCE_CONFIG_PATH = "models/sequence_config.json"
FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
FONT_PATH = next((path for path in FONT_CANDIDATES if os.path.exists(path)), None)

IMG_SIZE = (64, 64)
SMOOTHING_FRAMES = 5  # Количество кадров для сглаживания
# В начале файла после импортов добавьте константы:
# ============================================================================
# КОНФИГУРАЦИЯ ОКНА
# ============================================================================
WINDOW_WIDTH = 1280  # Увеличенная ширина
WINDOW_HEIGHT = 720  # Увеличенная высота

# Размеры шрифтов (уменьшены пропорционально)
FONT_SIZE_TITLE = 28       # было 32
FONT_SIZE_GESTURE = 36     # было 48
FONT_SIZE_CONFIDENCE = 20  # было 28
FONT_SIZE_STATUS = 22      # было 26
FONT_SIZE_HELP = 18        # было 24
FONT_SIZE_MODE = 16        # было 20

# Высоты панелей
TOP_PANEL_HEIGHT = 150     # было 200
BOTTOM_PANEL_HEIGHT = 50   # было 60

# ============================================================================
# ФУНКЦИИ ДЛЯ ОТРИСОВКИ ТЕКСТА
# ============================================================================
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


def normalize_landmarks(landmarks):
    points = np.asarray(landmarks, dtype=np.float32)
    normalized = points.copy()
    normalized -= normalized[0]

    scale = np.linalg.norm(normalized[9])
    if scale > 1e-6:
        normalized /= scale

    return normalized.reshape(-1)


# ============================================================================
# ДЕТЕКЦИЯ РУКИ
# ============================================================================
def detect_hand_improved(frame):
    """
    Улучшенная детекция руки через цвет кожи
    Возвращает (x, y, w, h) или None
    """
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)

    lower_skin = np.array([0, 135, 85], dtype=np.uint8)
    upper_skin = np.array([255, 170, 120], dtype=np.uint8)

    mask = cv2.inRange(ycrcb, lower_skin, upper_skin)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)

    if area < 15000:
        return None

    perimeter = cv2.arcLength(largest_contour, True)
    if perimeter == 0:
        return None

    compactness = 4 * np.pi * area / (perimeter * perimeter)

    if compactness < 0.15 or compactness > 0.9:
        return None

    x, y, w, h = cv2.boundingRect(largest_contour)

    aspect_ratio = float(w) / h if h > 0 else 0
    if aspect_ratio < 0.3 or aspect_ratio > 3.0:
        return None

    padding = 40
    h_frame, w_frame = frame.shape[:2]

    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(w_frame - x, w + 2 * padding)
    h = min(h_frame - y, h + 2 * padding)

    return (x, y, w, h)


def download_mediapipe_model():
    """Скачивание модели MediaPipe с обработкой SSL"""
    model_path = 'hand_landmarker.task'

    if os.path.exists(model_path):
        return model_path

    try:
        import urllib.request
        import ssl

        ssl._create_default_https_context = ssl._create_unverified_context

        print("Скачивание модели MediaPipe...")
        url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'

        urllib.request.urlretrieve(url, model_path)
        print("✓ Модель скачана")
        return model_path

    except Exception as e:
        print(f"⚠ Ошибка скачивания модели: {e}")
        return None


# realtime_rsl.py - ЗАМЕНИТЬ класс MediaPipeHandDetector

class MediaPipeHandDetector:
    """Ленивая инициализация MediaPipe"""

    def __init__(self):
        self.detector = None
        self.mp = None
        self._initialized = False

    def _lazy_init(self):
        """Инициализация при первом вызове"""
        if self._initialized:
            return

        print("⏳ Инициализация MediaPipe (первый запуск)...")
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            model_path = download_mediapipe_model()

            if model_path and os.path.exists(model_path):
                base_options = python.BaseOptions(model_asset_path=model_path)
                options = vision.HandLandmarkerOptions(
                    base_options=base_options,
                    num_hands=1,
                    min_hand_detection_confidence=0.6,
                    min_hand_presence_confidence=0.6,
                    min_tracking_confidence=0.6
                )
                self.detector = vision.HandLandmarker.create_from_options(options)
                self.mp = mp
                print("✓ MediaPipe готов")
            else:
                print("⚠ Модель MediaPipe не найдена")

        except Exception as e:
            print(f"⚠ MediaPipe недоступен: {e}")
            self.detector = None

        self._initialized = True

    def ensure_ready(self):
        """Гарантирует инициализацию детектора и сообщает его доступность."""
        if not self._initialized:
            self._lazy_init()

        return self.detector is not None and self.mp is not None

    def detect(self, frame):
        """Детекция с ленивой инициализацией"""
        detection = self.detect_with_landmarks(frame)
        if detection is None:
            return None

        return detection["bbox"]

    def detect_with_landmarks(self, frame):
        """Детекция bbox и landmarks с ленивой инициализацией."""
        if not self._initialized:
            self._lazy_init()

        if self.detector is None or self.mp is None:
            return None

        try:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=frame_rgb)
            result = self.detector.detect(mp_image)

            if not result.hand_landmarks:
                return None

            hand_landmarks = result.hand_landmarks[0]
            landmarks_array = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks],
                dtype=np.float32
            )
            h, w = frame.shape[:2]

            x_coords = [lm.x * w for lm in hand_landmarks]
            y_coords = [lm.y * h for lm in hand_landmarks]

            x_min = int(min(x_coords))
            x_max = int(max(x_coords))
            y_min = int(min(y_coords))
            y_max = int(max(y_coords))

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
        """Рисование точек руки"""
        if bbox:
            x, y, w, h = bbox
            cv2.circle(frame, (x, y), 8, (255, 0, 0), -1)
            cv2.circle(frame, (x + w, y), 8, (255, 0, 0), -1)
            cv2.circle(frame, (x, y + h), 8, (255, 0, 0), -1)
            cv2.circle(frame, (x + w, y + h), 8, (255, 0, 0), -1)
            cv2.circle(frame, (x + w // 2, y + h // 2), 8, (0, 0, 255), -1)


# ============================================================================
# КЛАСС ДЛЯ СГЛАЖИВАНИЯ ПРЕДСКАЗАНИЙ
# ============================================================================
class PredictionSmoother:
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.predictions = []

    def add_prediction(self, class_name, confidence):
        """Добавить предсказание"""
        self.predictions.append((class_name, confidence))
        if len(self.predictions) > self.window_size:
            self.predictions.pop(0)

    def get_smoothed_prediction(self):
        """Получить сглаженное предсказание (наиболее частое)"""
        if not self.predictions:
            return None, 0.0

        # Подсчитываем частоту каждого класса
        class_counts = {}
        class_confidences = {}

        for class_name, conf in self.predictions:
            if class_name not in class_counts:
                class_counts[class_name] = 0
                class_confidences[class_name] = []
            class_counts[class_name] += 1
            class_confidences[class_name].append(conf)

        # Находим наиболее частый класс
        most_common = max(class_counts.items(), key=lambda item: item[1])[0]
        avg_confidence = np.mean(class_confidences[most_common])

        return most_common, avg_confidence

    def reset(self):
        """Сбросить историю"""
        self.predictions = []


# realtime_rsl.py - ДОБАВИТЬ функцию перед main()

def show_loading_screen(cap, message="Загрузка модели..."):
    """Показ экрана загрузки во время инициализации"""
    ret, frame = cap.read()
    if ret:
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # Затемнение
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.3, overlay, 0.7, 0)

        # Текст загрузки
        from PIL import Image, ImageDraw, ImageFont
        import numpy as np

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(img_pil)

        try:
            font = ImageFont.truetype(FONT_PATH, 36)  # было 48
        except:
            font = ImageFont.load_default()

        # Центрирование текста
        bbox = draw.textbbox((0, 0), message, font=font)
        text_width = bbox[2] - bbox[0]
        text_x = (w - text_width) // 2
        text_y = h // 2 - 30

        draw.text((text_x, text_y), message, font=font, fill=(255, 255, 255))

        # Анимация загрузки
        import time
        dots = int((time.time() % 1.5) / 0.5)
        loading_text = "." * dots
        draw.text((text_x + text_width + 10, text_y), loading_text, font=font, fill=(0, 255, 255))

        frame_rgb = np.array(img_pil)
        frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        cv2.imshow("Распознавание жестов РЖЯ", frame)
        cv2.waitKey(1)

# ============================================================================
# ГЛАВНАЯ ФУНКЦИЯ
# ============================================================================
def main():
    print("=" * 70)
    print("РАСПОЗНАВАНИЕ ЖЕСТОВ РЖЯ В РЕАЛЬНОМ ВРЕМЕНИ")
    print("=" * 70)

    # ========================================================================
    # НАЗВАНИЕ ОКНА (ASCII-безопасное)
    # ========================================================================
    WINDOW_NAME = "RSL Gesture Recognition"

    # ========================================================================
    # ЭТАП 1: БЫСТРАЯ ИНИЦИАЛИЗАЦИЯ КАМЕРЫ
    # ========================================================================
    print("\n[1/4] Инициализация камеры...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Не удалось открыть камеру")
        return

    # ИСПРАВЛЕНО: Увеличенное разрешение камеры
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WINDOW_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WINDOW_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print("✓ Камера готова")

    # ИСПРАВЛЕНО: Фиксированный размер окна
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)

    print(f"✓ Размер окна: {WINDOW_WIDTH}x{WINDOW_HEIGHT}")

    # ========================================================================
    # ЭТАП 2: ПРОВЕРКА МОДЕЛИ
    # ========================================================================
    print("\n[2/4] Проверка модели...")

    sequence_mode = (
        os.path.exists(SEQUENCE_MODEL_PATH)
        and os.path.exists(SEQUENCE_CLASS_INDICES_PATH)
        and os.path.exists(SEQUENCE_CONFIG_PATH)
    )

    active_model_path = SEQUENCE_MODEL_PATH if sequence_mode else MODEL_PATH
    active_indices_path = SEQUENCE_CLASS_INDICES_PATH if sequence_mode else CLASS_INDICES_PATH

    if not os.path.exists(active_model_path):
        cap.release()
        print(f"\n❌ ОШИБКА: Модель не найдена по пути {active_model_path}")
        print("Пожалуйста, сначала обучите модель!")
        return

    if not os.path.exists(active_indices_path):
        cap.release()
        print(f"\n❌ ОШИБКА: Файл классов не найден: {active_indices_path}")
        return

    print("✓ Файлы модели найдены")

    # ========================================================================
    # ФУНКЦИЯ ЗАГРУЗКИ С АНИМАЦИЕЙ
    # ========================================================================
    def show_loading_screen(message="Загрузка..."):
        """Показ экрана загрузки"""
        ret, frame = cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Затемнение
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
            frame = cv2.addWeighted(frame, 0.3, overlay, 0.7, 0)

            # Текст загрузки
            import time
            dots = "." * (int(time.time() * 2) % 4)
            full_message = message + dots

            frame = draw_text_pillow(frame, full_message, (w // 2 - 200, h // 2 - 30), 48, (255, 255, 255))

            cv2.imshow(WINDOW_NAME, frame)
            cv2.waitKey(1)

    # ========================================================================
    # ЭТАП 3: ЗАГРУЗКА МОДЕЛИ (с визуализацией)
    # ========================================================================
    print("\n[3/4] Загрузка нейронной сети...")

    import threading

    model = None
    class_indices = None
    idx_to_class = None
    loading_error = None
    sequence_config = None

    def load_model_thread():
        nonlocal model, class_indices, idx_to_class, loading_error, sequence_config
        try:
            # Загрузка модели
            model = load_model(active_model_path)

            # Загрузка классов
            with open(active_indices_path, "r", encoding="utf-8") as f:
                class_indices = json.load(f)

            if sequence_mode:
                with open(SEQUENCE_CONFIG_PATH, "r", encoding="utf-8") as f:
                    sequence_config = json.load(f)

            idx_to_class = {v: k for k, v in class_indices.items()}

        except Exception as e:
            loading_error = str(e)

    # Запускаем загрузку в отдельном потоке
    load_thread = threading.Thread(target=load_model_thread)
    load_thread.start()

    # Показываем анимацию загрузки
    while load_thread.is_alive():
        show_loading_screen("Загрузка модели")

    load_thread.join()

    # Проверка ошибок
    if loading_error:
        cap.release()
        cv2.destroyAllWindows()
        print(f"❌ Ошибка загрузки модели: {loading_error}")
        return

    if model is None:
        cap.release()
        cv2.destroyAllWindows()
        print("❌ Модель не загружена")
        return

    if idx_to_class is None:
        cap.release()
        cv2.destroyAllWindows()
        print("❌ Индексы классов не загружены")
        return

    num_classes = len(idx_to_class)
    model_label = "GRU sequence" if sequence_mode else "CNN image"
    print(f"✓ Модель загружена ({model_label}, {num_classes} классов)")

    # ========================================================================
    # ЭТАП 4: ИНИЦИАЛИЗАЦИЯ ДЕТЕКТОРА (ленивая)
    # ========================================================================
    print("\n[4/4] Подготовка детектора руки...")

    detector = MediaPipeHandDetector()
    force_skin_detector = False

    if sequence_mode and not detector.ensure_ready():
        if os.path.exists(MODEL_PATH) and os.path.exists(CLASS_INDICES_PATH):
            print("⚠ MediaPipe недоступен, переключение на CNN fallback")
            model = load_model(MODEL_PATH)
            with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as f:
                class_indices = json.load(f)
            idx_to_class = {v: k for k, v in class_indices.items()}
            sequence_mode = False
            sequence_config = None
            force_skin_detector = True
        else:
            cap.release()
            cv2.destroyAllWindows()
            print("❌ GRU-модель найдена, но MediaPipe недоступен и CNN fallback отсутствует")
            return

    print("✓ Детектор готов (MediaPipe загрузится при первом использовании)")

    # ========================================================================
    # ИНИЦИАЛИЗАЦИЯ ЗАВЕРШЕНА
    # ========================================================================
    smoother = PredictionSmoother(window_size=SMOOTHING_FRAMES)
    landmark_buffer = deque(maxlen=(sequence_config or {}).get("sequence_length", 30))
    include_velocity = bool((sequence_config or {}).get("include_velocity", False))

    print("\n" + "=" * 70)
    print("✓ СИСТЕМА ГОТОВА К РАБОТЕ")
    print("=" * 70)
    print("\nУправление:")
    print("  Q - выход")
    print("  R - сброс сглаживания")
    if not sequence_mode:
        print("  M - переключить детектор (MediaPipe ↔ цвет кожи)")
    print("\n" + "=" * 70 + "\n")

    # ========================================================================
    # ОСНОВНОЙ ЦИКЛ РАСПОЗНАВАНИЯ
    # ========================================================================
    frame_count = 0
    use_mediapipe = not force_skin_detector

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Не удалось получить кадр")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        frame_count += 1

        # ====================================================================
        # ДЕТЕКЦИЯ РУКИ
        # ====================================================================
        detection = detector.detect_with_landmarks(frame) if use_mediapipe else None

        if sequence_mode:
            hand_bbox = detection["bbox"] if detection else None
        elif use_mediapipe:
            hand_bbox = detection["bbox"] if detection else None
        else:
            hand_bbox = detect_hand_improved(frame)

        hand_detected = hand_bbox is not None

        predicted_class = None
        confidence = 0.0
        smoothed_class = None
        smoothed_conf = 0.0

        # ====================================================================
        # РАСПОЗНАВАНИЕ ЖЕСТА
        # ====================================================================
        if hand_detected and hand_bbox is not None:
            x, y, w_box, h_box = hand_bbox

            if sequence_mode:
                try:
                    if detection is not None:
                        landmark_buffer.append(detection["normalized"])

                    if len(landmark_buffer) == landmark_buffer.maxlen:
                        sequence = np.asarray(landmark_buffer, dtype=np.float32)
                        features = prepare_sequence_features(sequence, include_velocity=include_velocity)
                        predictions = model.predict(np.expand_dims(features, axis=0), verbose=0)
                        class_idx = np.argmax(predictions[0])
                        confidence = float(predictions[0][class_idx])
                        predicted_class = idx_to_class[class_idx]

                        if confidence > 0.55:
                            smoother.add_prediction(predicted_class, confidence)

                except Exception as e:
                    print(f"Ошибка распознавания: {e}")
            else:
                roi = frame[y:y + h_box, x:x + w_box]

                if roi.size > 0:
                    try:
                        # Подготовка изображения
                        roi_resized = cv2.resize(roi, IMG_SIZE)
                        roi_normalized = roi_resized.astype('float32') / 255.0
                        roi_input = np.expand_dims(roi_normalized, axis=0)

                        # Предсказание
                        predictions = model.predict(roi_input, verbose=0)
                        class_idx = np.argmax(predictions[0])
                        confidence = float(predictions[0][class_idx])
                        predicted_class = idx_to_class[class_idx]

                        # Добавляем в сглаживатель
                        if confidence > 0.6:
                            smoother.add_prediction(predicted_class, confidence)

                    except Exception as e:
                        print(f"Ошибка распознавания: {e}")

            # Рисуем bbox
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 3)

            if use_mediapipe and detector._initialized:
                detector.draw_landmarks(frame, hand_bbox)

        else:
            # Если рука не обнаружена - сбрасываем
            smoother.reset()
            if sequence_mode:
                landmark_buffer.clear()

        # Получаем сглаженное предсказание
        smoothed_class, smoothed_conf = smoother.get_smoothed_prediction()

        # ====================================================================
        # ОТРИСОВКА ИНТЕРФЕЙСА
        # ====================================================================

        # Чёрная полоса сверху
        cv2.rectangle(frame, (0, 0), (w, TOP_PANEL_HEIGHT), (0, 0, 0), -1)

        # Статус детекции
        if hand_detected:
            status_text = "✓ Рука обнаружена"
            status_color = (0, 255, 0)
        else:
            status_text = "⚠ Покажите руку"
            status_color = (0, 165, 255)

        frame = draw_text_pillow(frame, status_text, (20, 15), FONT_SIZE_TITLE, status_color)

        # Распознанный жест
        if smoothed_class and smoothed_conf > 0.5:
            gesture_text = f"Жест: {smoothed_class}"
            conf_text = f"Уверенность: {smoothed_conf * 100:.1f}%"

            frame = draw_text_pillow(frame, gesture_text, (20, 50), FONT_SIZE_GESTURE, (0, 255, 255))
            frame = draw_text_pillow(frame, conf_text, (20, 95), FONT_SIZE_CONFIDENCE, (255, 255, 255))

            # Полоска уверенности
            bar_y = TOP_PANEL_HEIGHT - 25
            bar_width = int((w - 40) * smoothed_conf)
            cv2.rectangle(frame, (20, bar_y), (w - 20, bar_y + 15), (50, 50, 50), -1)
            cv2.rectangle(frame, (20, bar_y), (20 + bar_width, bar_y + 15), (0, 255, 0), -1)
            cv2.rectangle(frame, (20, bar_y), (w - 20, bar_y + 15), (255, 255, 255), 2)

        else:
            no_gesture_text = "Жест не распознан"
            frame = draw_text_pillow(frame, no_gesture_text, (20, 60), FONT_SIZE_STATUS, (150, 150, 150))

        # Чёрная полоса снизу
        cv2.rectangle(frame, (0, h - BOTTOM_PANEL_HEIGHT), (w, h), (0, 0, 0), -1)

        help_text = "Q: выход | R: сброс" if sequence_mode else "Q: выход | R: сброс | M: детектор"
        frame = draw_text_pillow(frame, help_text, (20, h - BOTTOM_PANEL_HEIGHT + 10), FONT_SIZE_HELP, (200, 200, 200))

        # Режим детектора
        detector_mode = "MediaPipe" if use_mediapipe else "Цвет кожи"
        model_mode = "GRU sequence" if sequence_mode else "CNN image"
        mode_text = f"Режим: {detector_mode} | Модель: {model_mode}"
        mode_text_width = len(mode_text) * 10  # Приблизительная ширина
        frame = draw_text_pillow(frame, mode_text, (w - 250, h - BOTTOM_PANEL_HEIGHT + 10), FONT_SIZE_MODE,
                                 (150, 150, 150))

        if sequence_mode:
            buffer_text = f"Буфер: {len(landmark_buffer)}/{landmark_buffer.maxlen}"
            frame = draw_text_pillow(frame, buffer_text, (w - 250, 20), FONT_SIZE_MODE, (180, 180, 180))

        # ====================================================================
        # ПОКАЗЫВАЕМ КАДР
        # ====================================================================
        cv2.imshow(WINDOW_NAME, frame)

        # ====================================================================
        # ОБРАБОТКА КЛАВИШ
        # ====================================================================
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("\nЗавершение работы...")
            break
        elif key == ord('r'):
            smoother.reset()
            landmark_buffer.clear()
            print("Сглаживание сброшено")
        elif key == ord('m'):
            if sequence_mode:
                print("Для GRU-модели доступен только MediaPipe detector")
            else:
                use_mediapipe = not use_mediapipe
                mode = "MediaPipe" if use_mediapipe else "цвет кожи"
                print(f"Переключено на детекцию по {mode}")

    # ========================================================================
    # ЗАВЕРШЕНИЕ
    # ========================================================================
    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 70)
    print("РАСПОЗНАВАНИЕ ЗАВЕРШЕНО")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()