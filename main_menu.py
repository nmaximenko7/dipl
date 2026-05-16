import tkinter as tk
from tkinter import ttk, messagebox
import subprocess
import sys
import os


class MainMenu:
    def __init__(self, root):
        self.root = root
        self.root.title("Система распознавания жестового языка")
        self.root.geometry("600x400")
        self.root.resizable(False, False)

        # Центрирование окна
        self.center_window()

        # Заголовок
        title_label = tk.Label(
            root,
            text="Система распознавания жестового языка",
            font=("Arial", 18, "bold"),
            pady=20
        )
        title_label.pack()

        # Описание
        desc_label = tk.Label(
            root,
            text="Выберите режим работы:",
            font=("Arial", 12),
            pady=10
        )
        desc_label.pack()

        # Кнопка "Обучение модели"
        train_btn = tk.Button(
            root,
            text="Обучение модели",
            font=("Arial", 14),
            width=25,
            height=2,
            bg="#4CAF50",
            fg="white",
            command=self.open_training_menu
        )
        train_btn.pack(pady=20)

        # Кнопка "Распознавание жестов"
        recognize_btn = tk.Button(
            root,
            text="Распознавание жестов",
            font=("Arial", 14),
            width=25,
            height=2,
            bg="#2196F3",
            fg="white",
            command=self.start_recognition
        )
        recognize_btn.pack(pady=10)

        # Кнопка "Выход"
        exit_btn = tk.Button(
            root,
            text="Выход",
            font=("Arial", 12),
            width=15,
            command=root.quit
        )
        exit_btn.pack(pady=20)

    def center_window(self):
        """Центрирование окна на экране"""
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')

    def open_training_menu(self):
        """Открыть меню обучения"""
        self.root.destroy()
        train_window = tk.Tk()
        TrainingMenu(train_window)
        train_window.mainloop()

    def start_recognition(self):
        """Запустить распознавание жестов"""
        if not os.path.exists("models/rsl_gru.h5") and not os.path.exists("models/rsl_cnn.h5"):
            messagebox.showerror("Ошибка", "Модель не найдена!\nСначала обучите модель.")
            return

        self.root.withdraw()
        try:
            subprocess.run([sys.executable, "realtime_rsl.py"], check=True)
        except subprocess.CalledProcessError as error:
            messagebox.showerror("Ошибка", f"Не удалось запустить распознавание.\n\nКод возврата: {error.returncode}")
        finally:
            self.root.deiconify()

    def restart_main_menu(self):
        """Перезапуск главного меню"""
        root = tk.Tk()
        MainMenu(root)
        root.mainloop()


class TrainingMenu:
    def __init__(self, root):
        self.root = root
        self.root.title("Обучение модели")
        self.root.geometry("600x550")
        self.root.resizable(False, False)

        # Центрирование окна
        self.center_window()

        # Заголовок
        title_label = tk.Label(
            root,
            text="Создание датасета и обучение",
            font=("Arial", 16, "bold"),
            pady=20
        )
        title_label.pack()

        # Инструкция
        instruction_label = tk.Label(
            root,
            text="1. Введите букву и запишите landmark-последовательности\n2. После сбора данных нажмите 'Обучить модель GRU'",
            font=("Arial", 10),
            fg="gray",
            justify=tk.LEFT
        )
        instruction_label.pack(pady=5)

        # Ввод буквы
        letter_frame = tk.Frame(root)
        letter_frame.pack(pady=15)

        tk.Label(
            letter_frame,
            text="Введите букву (русская):",
            font=("Arial", 12)
        ).pack(side=tk.LEFT, padx=5)

        self.letter_entry = tk.Entry(
            letter_frame,
            font=("Arial", 14),
            width=5,
            justify=tk.CENTER
        )
        self.letter_entry.pack(side=tk.LEFT, padx=5)

        # Выбор типа жеста
        type_frame = tk.LabelFrame(root, text="Тип жеста", font=("Arial", 11), padx=20, pady=10)
        type_frame.pack(pady=20, padx=50, fill=tk.BOTH)

        self.gesture_type = tk.StringVar(value="static")

        tk.Radiobutton(
            type_frame,
            text="Статический жест",
            variable=self.gesture_type,
            value="static",
            font=("Arial", 11)
        ).pack(anchor=tk.W, pady=5)

        tk.Radiobutton(
            type_frame,
            text="Динамический жест",
            variable=self.gesture_type,
            value="dynamic",
            font=("Arial", 11)
        ).pack(anchor=tk.W, pady=5)

        # Кнопка "Создать датасет"
        create_dataset_btn = tk.Button(
            root,
            text="📷 Записать последовательности",
            font=("Arial", 13),
            width=20,
            height=2,
            bg="#FF9800",
            fg="white",
            command=self.create_dataset
        )
        create_dataset_btn.pack(pady=15)

        # Кнопка "Обучить модель"
        train_model_btn = tk.Button(
            root,
            text="🚀 Обучить GRU-модель",
            font=("Arial", 13),
            width=20,
            height=2,
            bg="#4CAF50",
            fg="white",
            command=self.train_model
        )
        train_model_btn.pack(pady=10)

        # Кнопка "Назад"
        back_btn = tk.Button(
            root,
            text="← Назад в главное меню",
            font=("Arial", 11),
            command=self.back_to_main
        )
        back_btn.pack(pady=15)

    def center_window(self):
        """Центрирование окна на экране"""
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')

    def create_dataset(self):
        """Запуск создания датасета"""
        letter = self.letter_entry.get().strip().upper()

        if not letter:
            messagebox.showerror("Ошибка", "Введите букву!")
            return

        if len(letter) != 1:
            messagebox.showerror("Ошибка", "Введите только одну букву!")
            return

        # Проверка на русскую букву
        if not ('А' <= letter <= 'Я' or letter == 'Ё'):
            messagebox.showerror("Ошибка", "Введите русскую букву!")
            return

        gesture_type = self.gesture_type.get()

        messagebox.showinfo("Информация",
                            f"Будет записан sequence-датасет для буквы '{letter}'.\n\nНажмите ПРОБЕЛ для записи последовательности.\nНажмите Q для завершения.")

        self.root.withdraw()  # Скрываем окно вместо destroy
        subprocess.run([sys.executable, "capture_dataset_landmarks.py", letter, gesture_type])

        self.root.deiconify()  # Возвращаем окно
        messagebox.showinfo("Готово", f"Последовательности для буквы '{letter}' записаны!")

    def train_model(self):
        """Запуск обучения модели с отображением прогресса"""
        # Проверка наличия данных
        if not os.path.exists("raw_dataset_landmarks"):
            messagebox.showerror("Ошибка", "Датасет не найден!\n\nСначала создайте датасет для хотя бы одной буквы.")
            return

        # Проверка, что есть хотя бы один класс
        classes = [d for d in os.listdir("raw_dataset_landmarks") if os.path.isdir(os.path.join("raw_dataset_landmarks", d))]
        if not classes:
            messagebox.showerror("Ошибка", "В датасете нет ни одного класса!\n\nСоздайте датасет для букв.")
            return

        # Окно прогресса
        self.progress_window = tk.Toplevel(self.root)
        self.progress_window.title("Обучение модели")
        self.progress_window.geometry("550x300")
        self.progress_window.resizable(False, False)
        self.progress_window.transient(self.root)
        self.progress_window.grab_set()

        # Центрирование окна прогресса
        self.progress_window.update_idletasks()
        x = (self.progress_window.winfo_screenwidth() // 2) - (550 // 2)
        y = (self.progress_window.winfo_screenheight() // 2) - (300 // 2)
        self.progress_window.geometry(f'550x300+{x}+{y}')

        tk.Label(
            self.progress_window,
            text="Обучение модели",
            font=("Arial", 16, "bold")
        ).pack(pady=20)

        # Прогресс бар
        self.progress_var = tk.DoubleVar()
        progress_bar = ttk.Progressbar(
            self.progress_window,
            variable=self.progress_var,
            maximum=100,
            length=450,
            mode='determinate'
        )
        progress_bar.pack(pady=20)

        # Процент
        self.percent_label = tk.Label(
            self.progress_window,
            text="0%",
            font=("Arial", 14, "bold")
        )
        self.percent_label.pack(pady=5)

        # Статус
        self.status_label = tk.Label(
            self.progress_window,
            text="Подготовка...",
            font=("Arial", 11),
            fg="blue"
        )
        self.status_label.pack(pady=10)

        # Детальная информация
        self.detail_label = tk.Label(
            self.progress_window,
            text="",
            font=("Arial", 9),
            fg="gray"
        )
        self.detail_label.pack(pady=5)

        # Запуск обучения в отдельном потоке
        import threading
        training_thread = threading.Thread(target=self.run_training)
        training_thread.daemon = True
        training_thread.start()

    def run_training(self):
        """Процесс обучения с детальной обработкой ошибок"""
        try:
            # Шаг 1: Разделение датасета
            self.update_progress(5, "Разделение данных...", "")

            result = subprocess.run(
                [sys.executable, "split_landmark_dataset.py"],
                check=True,
                capture_output=True,
                text=True
            )

            self.update_progress(10, "Данные разделены", "")

            # Шаг 2: Обучение
            self.update_progress(15, "Обучение модели...", "Загрузка данных")

            process = subprocess.Popen(
                [sys.executable, "train_rsl_sequence_model.py"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1
            )

            # Чтение вывода
            stderr_output = []
            for line in process.stdout:
                line = line.strip()

                if line.startswith("PROGRESS:"):
                    try:
                        percent = int(line.split(":")[1])
                        scaled_percent = 15 + (percent * 0.8)
                        self.update_progress(
                            scaled_percent,
                            f"Обучение: эпоха {percent // 5}/20",
                            line
                        )
                    except:
                        pass
                elif "ERROR" in line or "Ошибка" in line:
                    stderr_output.append(line)
                    print(f"ОШИБКА: {line}")
                else:
                    self.update_detail(line[:80])

            # Ждём завершения процесса
            process.wait()

            if process.returncode != 0:
                error_msg = "\n".join(stderr_output)
                raise Exception(f"Ошибка при обучении модели:\n{error_msg}")

            # Завершение
            self.update_progress(95, "Сохранение модели...", "")
            self.root.after(500)

            self.update_progress(100, "✓ Обучение завершено!", "")
            self.root.after(1500, self.finish_training)

        except subprocess.CalledProcessError as e:
            error_details = f"Код возврата: {e.returncode}\n"
            if e.output:
                error_details += f"Вывод: {e.output}\n"
            if e.stderr:
                error_details += f"Ошибки: {e.stderr}"
            self.show_error(f"Ошибка при обучении:\n{error_details}")

        except FileNotFoundError as e:
            self.show_error(f"Файл не найден:\n{str(e)}\n\nПроверьте наличие датасета!")

        except Exception as e:
            self.show_error(f"Неожиданная ошибка:\n{type(e).__name__}: {str(e)}")

    def update_progress(self, percent, status, detail):
        """Обновление прогресса"""

        def update():
            self.progress_var.set(percent)
            self.percent_label.config(text=f"{int(percent)}%")
            self.status_label.config(text=status)
            if detail:
                self.detail_label.config(text=detail[:80])

        self.root.after(0, update)

    def update_detail(self, detail):
        """Безопасное обновление текста из фонового потока."""

        def update():
            self.detail_label.config(text=detail)

        self.root.after(0, update)

    def finish_training(self):
        """Завершение обучения"""
        self.progress_window.destroy()
        messagebox.showinfo("Успех", "GRU-модель успешно обучена!\n\nТеперь вы можете использовать распознавание статических и динамических жестов.")

    def show_error(self, message):
        """Показать ошибку"""

        def show():
            self.progress_window.destroy()
            messagebox.showerror("Ошибка", message)

        self.root.after(0, show)

    def back_to_main(self):
        """Возврат в главное меню"""
        self.root.destroy()
        root = tk.Tk()
        MainMenu(root)
        root.mainloop()


if __name__ == "__main__":
    root = tk.Tk()
    MainMenu(root)
    root.mainloop()