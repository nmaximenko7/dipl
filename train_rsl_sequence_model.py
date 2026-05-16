import json
import os
import sys
import traceback

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import Callback

from sequence_model_utils import pad_or_trim_sequence, prepare_sequence_features


DATASET_DIR = "rsl_landmark_dataset"
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "test")
MODEL_PATH = "models/rsl_gru.h5"
CLASS_INDICES_PATH = "models/class_indices_gru.json"
HISTORY_PATH = "models/training_history_gru.json"
CONFIG_PATH = "models/sequence_config.json"

SEQUENCE_LENGTH = 30
BATCH_SIZE = 32
EPOCHS = 30
INCLUDE_VELOCITY = True

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


try:
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU_FOUND:{len(gpus)}")
    else:
        print("CPU_MODE")
except Exception as error:
    print(f"GPU_ERROR:{error}")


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
        loss = logs.get("loss", 0)
        accuracy = logs.get("accuracy", 0)
        val_loss = logs.get("val_loss", 0)
        val_accuracy = logs.get("val_accuracy", 0)
        print(f"Epoch {epoch + 1}/{self.total_epochs}")
        print(f"loss: {loss:.4f} - acc: {accuracy:.4f} - val_loss: {val_loss:.4f} - val_acc: {val_accuracy:.4f}")
        sys.stdout.flush()

    def on_train_begin(self, logs=None):
        print("TRAINING_START")
        sys.stdout.flush()

    def on_train_end(self, logs=None):
        print("TRAINING_END")
        sys.stdout.flush()


def load_split(split_dir, class_indices):
    sequences = []
    labels = []

    for class_name, class_index in sorted(class_indices.items(), key=lambda item: item[1]):
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_dir):
            continue

        file_names = sorted(
            file_name for file_name in os.listdir(class_dir)
            if file_name.endswith(".npy")
        )

        for file_name in file_names:
            file_path = os.path.join(class_dir, file_name)
            sequence = np.load(file_path).astype(np.float32)
            sequence = pad_or_trim_sequence(sequence, SEQUENCE_LENGTH)
            sequence = prepare_sequence_features(sequence, include_velocity=INCLUDE_VELOCITY)
            sequences.append(sequence)
            labels.append(class_index)

    if not sequences:
        raise ValueError(f"В папке {split_dir} не найдено последовательностей .npy")

    x_data = np.stack(sequences).astype(np.float32)
    y_data = tf.keras.utils.to_categorical(labels, num_classes=len(class_indices))
    return x_data, y_data


def main():
    print("=" * 70)
    print("ОБУЧЕНИЕ GRU-МОДЕЛИ ДЛЯ СТАТИЧЕСКИХ И ДИНАМИЧЕСКИХ ЖЕСТОВ")
    print("=" * 70)

    if not os.path.exists(TRAIN_DIR):
        raise FileNotFoundError(f"Папка {TRAIN_DIR} не найдена")

    if not os.path.exists(VAL_DIR):
        raise FileNotFoundError(f"Папка {VAL_DIR} не найдена")

    class_names = sorted(
        directory for directory in os.listdir(TRAIN_DIR)
        if os.path.isdir(os.path.join(TRAIN_DIR, directory))
    )
    if not class_names:
        raise ValueError(f"В папке {TRAIN_DIR} нет классов")

    class_indices = {class_name: index for index, class_name in enumerate(class_names)}
    print(f"✓ Найдено классов: {len(class_names)}")

    print("\nЗагрузка train split...")
    x_train, y_train = load_split(TRAIN_DIR, class_indices)
    print("Загрузка validation split...")
    x_val, y_val = load_split(VAL_DIR, class_indices)

    print(f"✓ Train: {x_train.shape}, labels: {y_train.shape}")
    print(f"✓ Val: {x_val.shape}, labels: {y_val.shape}")

    feature_dim = x_train.shape[-1]
    num_classes = len(class_indices)

    model = models.Sequential([
        layers.Input(shape=(SEQUENCE_LENGTH, feature_dim)),
        layers.GRU(128, dropout=0.2, recurrent_dropout=0.0),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        ProgressCallback(EPOCHS),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=0.00001,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=0,
        shuffle=True,
    )

    val_loss, val_accuracy = model.evaluate(x_val, y_val, verbose=0)
    print(f"✓ Validation Loss: {val_loss:.4f}")
    print(f"✓ Validation Accuracy: {val_accuracy * 100:.2f}%")

    os.makedirs("models", exist_ok=True)
    model.save(MODEL_PATH)

    with open(CLASS_INDICES_PATH, "w", encoding="utf-8") as file:
        json.dump(class_indices, file, ensure_ascii=False, indent=2)

    history_data = {
        "loss": [float(value) for value in history.history["loss"]],
        "accuracy": [float(value) for value in history.history["accuracy"]],
        "val_loss": [float(value) for value in history.history["val_loss"]],
        "val_accuracy": [float(value) for value in history.history["val_accuracy"]],
        "epochs": len(history.history["loss"]),
        "final_val_accuracy": float(val_accuracy),
        "final_val_loss": float(val_loss),
    }
    with open(HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(history_data, file, ensure_ascii=False, indent=2)

    config_data = {
        "sequence_length": SEQUENCE_LENGTH,
        "include_velocity": INCLUDE_VELOCITY,
        "feature_dim": feature_dim,
        "model_type": "gru",
    }
    with open(CONFIG_PATH, "w", encoding="utf-8") as file:
        json.dump(config_data, file, ensure_ascii=False, indent=2)

    print(f"✓ Модель: {MODEL_PATH}")
    print(f"✓ Классы: {CLASS_INDICES_PATH}")
    print(f"✓ История: {HISTORY_PATH}")
    print(f"✓ Конфиг: {CONFIG_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("ERROR: Критическая ошибка обучения")
        print(f"ERROR_TYPE: {type(error).__name__}")
        print(f"ERROR_MSG: {error}")
        traceback.print_exc()
        sys.exit(1)