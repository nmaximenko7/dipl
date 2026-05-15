import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import Callback
import json
import os
import sys
import traceback

# ============================================================================
# ПАРАМЕТРЫ
# ============================================================================
IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 15

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Настройка GPU/CPU
try:
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU_FOUND:{len(gpus)}")
    else:
        print("CPU_MODE")
except Exception as e:
    print(f"GPU_ERROR:{str(e)}")


# ============================================================================
# CALLBACK
# ============================================================================
class ProgressCallback(Callback):
    def __init__(self, total_epochs):
        super().__init__()
        self.total_epochs = total_epochs

    def on_epoch_begin(self, epoch, logs=None):
        print(f"EPOCH_START:{epoch + 1}")
        sys.stdout.flush()

    def on_epoch_end(self, epoch, logs=None):
        percent = int(((epoch + 1) / self.total_epochs) * 100)
        print(f"PROGRESS:{percent}")

        loss = logs.get('loss', 0)
        accuracy = logs.get('accuracy', 0)
        val_loss = logs.get('val_loss', 0)
        val_accuracy = logs.get('val_accuracy', 0)

        print(f"Epoch {epoch + 1}/{self.total_epochs}")
        print(f"loss: {loss:.4f} - acc: {accuracy:.4f} - val_loss: {val_loss:.4f} - val_acc: {val_accuracy:.4f}")
        sys.stdout.flush()

    def on_train_begin(self, logs=None):
        print("TRAINING_START")
        sys.stdout.flush()

    def on_train_end(self, logs=None):
        print("TRAINING_END")
        sys.stdout.flush()


# ============================================================================
# ОСНОВНАЯ ФУНКЦИЯ
# ============================================================================
def main():
    print("=" * 70)
    print("ОБУЧЕНИЕ МОДЕЛИ РАСПОЗНАВАНИЯ ЖЕСТОВ")
    print("=" * 70)

    train_dir = "rsl_dataset/train"
    val_dir = "rsl_dataset/test"

    # Проверка данных
    print("\nПроверка данных...")

    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Папка {train_dir} не найдена!")

    if not os.path.exists(val_dir):
        raise FileNotFoundError(f"Папка {val_dir} не найдена!")

    train_classes = [d for d in os.listdir(train_dir)
                     if os.path.isdir(os.path.join(train_dir, d))]

    if not train_classes:
        raise ValueError(f"В папке {train_dir} нет классов!")

    print(f"✓ Найдено классов: {len(train_classes)}")
    print(f"✓ Классы: {', '.join(sorted(train_classes)[:5])}...")

    # Генераторы данных
    print("\nСоздание генераторов данных...")

    train_datagen = ImageDataGenerator(
        rescale=1. / 255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=False,
        fill_mode='nearest'
    )

    val_datagen = ImageDataGenerator(rescale=1. / 255)

    print("Загрузка тренировочных данных...")
    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )

    print("Загрузка валидационных данных...")
    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    num_classes = train_gen.num_classes
    class_indices = train_gen.class_indices

    print(f"\n✓ Всего классов: {num_classes}")
    print(f"✓ Тренировочных изображений: {train_gen.samples}")
    print(f"✓ Валидационных изображений: {val_gen.samples}")

    if train_gen.samples == 0:
        raise ValueError("Нет тренировочных данных!")

    if val_gen.samples == 0:
        raise ValueError("Нет валидационных данных!")

    # Создание модели
    print("\nСоздание модели...")

    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),

        # Блок 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Блок 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Блок 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Dense слои
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    print("✓ Модель создана")
    model.summary()

    # Callbacks
    callbacks_list = [
        ProgressCallback(EPOCHS),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=0.00001,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        )
    ]

    # Обучение
    print("\n" + "=" * 70)
    print("НАЧАЛО ОБУЧЕНИЯ")
    print("=" * 70 + "\n")

    try:
        # ИСПРАВЛЕНО: убраны workers, use_multiprocessing, max_queue_size
        history = model.fit(
            train_gen,
            epochs=EPOCHS,
            validation_data=val_gen,
            callbacks=callbacks_list,
            verbose=0
        )

    except Exception as e:
        raise RuntimeError(f"Ошибка во время обучения: {str(e)}")

    print("\n" + "=" * 70)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print("=" * 70)

    # Оценка
    print("\nОценка модели...")
    val_loss, val_accuracy = model.evaluate(val_gen, verbose=0)
    print(f"✓ Validation Loss: {val_loss:.4f}")
    print(f"✓ Validation Accuracy: {val_accuracy * 100:.2f}%")

    # Сохранение
    print("\nСохранение модели...")
    os.makedirs("models", exist_ok=True)

    # Модель
    model_path = "models/rsl_cnn.h5"
    model.save(model_path)
    print(f"✓ Модель: {model_path}")

    # Классы
    class_indices_path = "models/class_indices.json"
    with open(class_indices_path, "w", encoding="utf-8") as f:
        json.dump(class_indices, f, ensure_ascii=False, indent=2)
    print(f"✓ Классы: {class_indices_path}")

    # История
    history_path = "models/training_history.json"
    history_dict = {
        'loss': [float(x) for x in history.history['loss']],
        'accuracy': [float(x) for x in history.history['accuracy']],
        'val_loss': [float(x) for x in history.history['val_loss']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']],
        'epochs': len(history.history['loss']),
        'final_val_accuracy': float(val_accuracy),
        'final_val_loss': float(val_loss)
    }

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2)
    print(f"✓ История: {history_path}")

    # Статистика
    print("\n" + "=" * 70)
    print("СТАТИСТИКА")
    print("=" * 70)
    print(f"Эпох обучено: {len(history.history['loss'])}")
    print(f"Лучшая val_accuracy: {max(history.history['val_accuracy']) * 100:.2f}%")
    print(f"Финальная val_accuracy: {val_accuracy * 100:.2f}%")
    print(f"Классов: {num_classes}")
    print("=" * 70)
    print("\n✓ ГОТОВО!\n")


# ============================================================================
# ЗАПУСК
# ============================================================================
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠ Обучение прервано")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ ОШИБКА: {type(e).__name__}")
        print(f"Сообщение: {str(e)}")
        print("\nТрассировка:")
        traceback.print_exc()
        sys.exit(1)