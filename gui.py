import customtkinter as ctk
from PIL import Image, ImageDraw # PIL = Python Imaging Library -> Biblioteca de processamento de imagem
from preprocess import ImagePreprocessor
from predictor import DigitPredictor
import numpy as np

class DigitRecognizerGUI:

    def __init__(self):

        # Janela principal

        self.root = ctk.CTk()
        self.root.title("Reconhecimento de Dígitos - Vinicius A Santos")
        self.root.geometry("600x620")
        self.root.resizable(True, True)
        self.predictor = DigitPredictor()

        # Canvas
        self.canvas_size = 500
        self.canvas_frame = ctk.CTkFrame(self.root,
                                         width=self.canvas_size,
                                         height=self.canvas_size)

        self.canvas_frame.grid(row=0, column=0)

        self.canvas = ctk.CTkCanvas(self.canvas_frame,
                                    width=self.canvas_size,
                                    height=self.canvas_size,
                                    bg="black",
                                    cursor="cross"
        )

        self.canvas.pack()


        self.image = Image.new(
            "L",
            (self.canvas_size, self.canvas_size),
            color=0
        )

        self.image_draw = ImageDraw.Draw(self.image)

        self.canvas.bind("<B1-Motion>", self.draw)


        # Botões

        button_frame = ctk.CTkFrame(
            self.root,
            width=170,
            height=500
        )

        button_frame.grid(
            row=0,
            column=1,
            padx=10
        )

        button_frame.grid_rowconfigure(0, weight=1)
        button_frame.grid_columnconfigure(0, weight=1)

        clear_button = ctk.CTkButton(
            button_frame,
            text="Limpar",
            width=100,
            command=self.clear_canvas
        )

        clear_button.grid(
            row=0,
            column=0,
            pady=10
        )

        predict_button = ctk.CTkButton(
            button_frame,
            text="Reconhecer",
            width=100,
            command=self.predict
        )

        predict_button.grid(
            row=1,
            column=0,
            pady=10
        )


        # Resultado

        self.result_frame = ctk.CTkFrame(self.root)
        self.result_frame.grid(row=1, column=0)

        # Grade de Classificação

        self.font_size = 32
        self.prob_font_size = 12

        self.prob_grid = {}

        digits = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]

        for index, digit in enumerate(digits):
            row = index // 5
            column = index % 5

            self.digit_frame = ctk.CTkFrame(self.result_frame,
                                            width=70,
                                            height=70
                                            )

            self.digit_frame.grid(row=row,
                                  column=column,
                                  padx=5,
                                  pady=5,
                                  )

            self.digit_frame.grid_propagate(False)

            self.digit_label = ctk.CTkLabel(self.digit_frame,
                                            text=str(digit),
                                            font=ctk.CTkFont(size=self.font_size,
                                                             weight="bold", )
                                            )
            self.digit_label.place(relx=0.5,
                                   rely=0.35,
                                   anchor="center", )

            self.classification_label = ctk.CTkLabel(self.digit_frame,
                                                     text="-%",
                                                     font=ctk.CTkFont(size=self.prob_font_size,
                                                                      weight="bold")
                                                     )
            self.classification_label.place(relx=0.5,
                                            rely=0.75,
                                            anchor="center")

            self.prob_grid[digit] = {
                "frame": self.digit_frame,
                "label": self.digit_label,
                "probability": self.classification_label
            }

        self.preprocessor = ImagePreprocessor()

    # --------------------------------------------------

    def draw(self, event):

        x = event.x
        y = event.y

        radius = 8

        # Desenha no Canvas
        self.canvas.create_oval(
            x - radius,
            y - radius,
            x + radius,
            y + radius,
            fill="white",
            outline="white"
        )

        # Desenha também na imagem Pillow
        self.image_draw.ellipse(
            (
                x - radius,
                y - radius,
                x + radius,
                y + radius
            ),
            fill=255
        )


    def clear_canvas(self):

        self.canvas.delete("all")

        self.image = Image.new(
            "L",
            (self.canvas_size, self.canvas_size),
            color=0
        )

        self.image_draw = ImageDraw.Draw(self.image)

        digits = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]

        for index, digit in enumerate(digits):
            row = index // 5
            column = index % 5

            self.digit_frame = ctk.CTkFrame(self.result_frame,
                                            width=70,
                                            height=70
                                            )

            self.digit_frame.grid(row=row,
                                  column=column,
                                  padx=5,
                                  pady=5,
                                  )

            self.digit_frame.grid_propagate(False)

            self.digit_label = ctk.CTkLabel(self.digit_frame,
                                            text=str(digit),
                                            font=ctk.CTkFont(size=self.font_size,
                                                             weight="bold", )
                                            )
            self.digit_label.place(relx=0.5,
                                   rely=0.35,
                                   anchor="center", )


            self.classification_label = ctk.CTkLabel(self.digit_frame,
                                                     text="-%",
                                                     font=ctk.CTkFont(size=self.prob_font_size,
                                                                      weight="bold")
                                                     )
            self.classification_label.place(relx=0.5,
                                            rely=0.75,
                                            anchor="center")

    # --------------------------------------------------

    def predict(self):

        try:

            image = self.preprocessor.preprocess(self.image)

            digit, confidence, probabilities = self.predictor.predict(image)

            self.refresh_prob(probabilities)

        except ValueError as e:

            self.result_label.configure(text=str(e))

    def refresh_prob(self, probabilities):
        digits = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]

        for index, digit in enumerate(digits):
            row = index // 5
            column = index % 5

            self.digit_frame = ctk.CTkFrame(self.result_frame,
                                            width=70,
                                            height=70
                                            )

            self.digit_frame.grid(row=row,
                                  column=column,
                                  padx=5,
                                  pady=5,
                                  )

            self.digit_frame.grid_propagate(False)


            if np.argmax(probabilities) == digit:

                self.digit_label = ctk.CTkLabel(self.digit_frame,
                                                text=str(digit),
                                                font=ctk.CTkFont(size=self.font_size,
                                                                 weight="bold", ),
                                                fg_color="green"
                                                )
                self.digit_label.place(relx=0.5,
                                       rely=0.35,
                                       anchor="center", )

                texto = f"{probabilities[digit]:.2%}"


                self.classification_label = ctk.CTkLabel(self.digit_frame,
                                                         text=texto,
                                                         font=ctk.CTkFont(size=self.prob_font_size,
                                                                          weight="bold"),
                                                         fg_color="green"
                                                         )
                self.classification_label.place(relx=0.5,
                                                rely=0.75,
                                                anchor="center")
            else:
                self.digit_label = ctk.CTkLabel(self.digit_frame,
                                                text=str(digit),
                                                font=ctk.CTkFont(size=self.font_size,
                                                                 weight="bold", )
                                                )
                self.digit_label.place(relx=0.5,
                                       rely=0.35,
                                       anchor="center", )
                texto = f"{probabilities[digit]:.2%}"

                self.classification_label = ctk.CTkLabel(self.digit_frame,
                                                         text=texto,
                                                         font=ctk.CTkFont(size=self.prob_font_size,
                                                                          weight="bold")
                                                         )
                self.classification_label.place(relx=0.5,
                                                rely=0.75,
                                                anchor="center")


    # --------------------------------------------------

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = DigitRecognizerGUI()
    app.run()