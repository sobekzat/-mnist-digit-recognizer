import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import joblib


MODEL_PATH = "results/best_model.joblib"
CANVAS_SIZE = 280
BRUSH_SIZE = 14


class DigitRecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Handwritten Digit Recognizer")

        try:
            self.model = joblib.load(MODEL_PATH)
        except Exception as e:
            messagebox.showerror("Model Load Error", f"Could not load model:\n{e}")
            self.root.destroy()
            return

        self.last_x = None
        self.last_y = None

        self.title_label = tk.Label(
            root,
            text="Draw a digit (0-9) and click Predict",
            font=("Arial", 14)
        )
        self.title_label.pack(pady=10)

        self.canvas = tk.Canvas(
            root,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black",
            cursor="cross"
        )
        self.canvas.pack()

        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.reset_draw)

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw_image = ImageDraw.Draw(self.image)

        self.result_label = tk.Label(
            root,
            text="Prediction: -",
            font=("Arial", 18, "bold")
        )
        self.result_label.pack(pady=10)

        self.button_frame = tk.Frame(root)
        self.button_frame.pack(pady=10)

        self.predict_button = tk.Button(
            self.button_frame,
            text="Predict",
            font=("Arial", 12),
            width=12,
            command=self.predict_digit
        )
        self.predict_button.grid(row=0, column=0, padx=5)

        self.clear_button = tk.Button(
            self.button_frame,
            text="Clear",
            font=("Arial", 12),
            width=12,
            command=self.clear_canvas
        )
        self.clear_button.grid(row=0, column=1, padx=5)

        self.save_button = tk.Button(
            self.button_frame,
            text="Save 28x28",
            font=("Arial", 12),
            width=12,
            command=self.save_processed
        )
        self.save_button.grid(row=0, column=2, padx=5)

    def start_draw(self, event):
        self.last_x = event.x
        self.last_y = event.y

    def draw(self, event):
        x, y = event.x, event.y

        if self.last_x is not None and self.last_y is not None:
            self.canvas.create_line(
                self.last_x, self.last_y, x, y,
                fill="white",
                width=BRUSH_SIZE,
                capstyle=tk.ROUND,
                smooth=True
            )

            self.draw_image.line(
                [self.last_x, self.last_y, x, y],
                fill=255,
                width=BRUSH_SIZE
            )

        self.last_x = x
        self.last_y = y

    def reset_draw(self, event):
        self.last_x = None
        self.last_y = None

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw_image = ImageDraw.Draw(self.image)
        self.result_label.config(text="Prediction: -")

    def preprocess_for_mnist(self, img):
        # img is 280x280 grayscale with white digit on black background
        arr = np.array(img)

        # Find bounding box of the digit
        coords = np.argwhere(arr > 20)
        if coords.size == 0:
            return None

        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1

        cropped = img.crop((x0, y0, x1, y1))

        # Resize while preserving aspect ratio so digit fits in 20x20
        cropped.thumbnail((20, 20))

        # Paste into center of 28x28 black canvas
        final_img = Image.new("L", (28, 28), color=0)
        paste_x = (28 - cropped.size[0]) // 2
        paste_y = (28 - cropped.size[1]) // 2
        final_img.paste(cropped, (paste_x, paste_y))

        # Convert to numpy and normalize
        arr28 = np.array(final_img, dtype=np.float32) / 255.0
        flat = arr28.flatten().reshape(1, -1)

        return flat, final_img

    def predict_digit(self):
        processed = self.preprocess_for_mnist(self.image)

        if processed is None:
            messagebox.showwarning("Empty Canvas", "Please draw a digit first.")
            return

        x_input, _ = processed

        try:
            pred = self.model.predict(x_input)[0]
            self.result_label.config(text=f"Prediction: {pred}")
        except Exception as e:
            messagebox.showerror("Prediction Error", str(e))

    def save_processed(self):
        processed = self.preprocess_for_mnist(self.image)

        if processed is None:
            messagebox.showwarning("Empty Canvas", "Please draw a digit first.")
            return

        _, final_img = processed
        final_img.save("drawn_digit_28x28.png")
        messagebox.showinfo("Saved", "Saved as drawn_digit_28x28.png")


if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognizerApp(root)
    root.mainloop()