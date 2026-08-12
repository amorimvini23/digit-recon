from PIL import Image
import numpy as np


class ImagePreprocessor:
    """
    Classe responsável por converter o desenho do usuário em uma imagem
    compatível com o modelo treinado no MNIST.
    """

    def __init__(self, output_size=28, digit_size=20, margin=20):
        self.output_size = output_size
        self.digit_size = digit_size
        self.margin = margin

    def preprocess(self, image):
        """
        Pipeline completo de pré-processamento.

        Parameters
        ----------
        image : PIL.Image
            Imagem desenhada pelo usuário.

        Returns
        -------
        numpy.ndarray
            Tensor com formato (1, 28, 28, 1)
        """

        # ---------------------------------------------------
        # 1. Localiza o desenho
        # ---------------------------------------------------
        bbox = image.getbbox()

        if bbox is None:
            raise ValueError("Nenhum desenho encontrado.")

        # ---------------------------------------------------
        # 2. Adiciona margem
        # ---------------------------------------------------
        left, upper, right, lower = bbox

        left = max(0, left - self.margin)
        upper = max(0, upper - self.margin)
        right = min(image.width, right + self.margin)
        lower = min(image.height, lower + self.margin)

        image = image.crop((left, upper, right, lower))

        # ---------------------------------------------------
        # 3. Redimensiona mantendo proporção
        # ---------------------------------------------------
        width, height = image.size

        scale = self.digit_size / max(width, height)

        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )

        # ---------------------------------------------------
        # 4. Cria imagem 28x28
        # ---------------------------------------------------
        canvas = Image.new(
            "L",
            (self.output_size, self.output_size),
            color=0
        )

        # ---------------------------------------------------
        # 5. Centraliza
        # ---------------------------------------------------
        x = (self.output_size - new_width) // 2
        y = (self.output_size - new_height) // 2

        canvas.paste(image, (x, y))

        # ---------------------------------------------------
        # 6. Converte para NumPy
        # ---------------------------------------------------
        image = np.array(canvas).astype(np.float32)

        # ---------------------------------------------------
        # 7. Normaliza
        # ---------------------------------------------------
        image /= 255.0

        # ---------------------------------------------------
        # 8. Adiciona dimensões da CNN
        # ---------------------------------------------------
        image = image.reshape(1, 28, 28, 1)
        canvas.save("preprocessado.png")
        return image