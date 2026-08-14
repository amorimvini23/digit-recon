import numpy as np
from tensorflow.keras.models import load_model

class DigitPredictor:
    """
    Classe responsável por carregar o modelo treinado e realizar a inferência.
    """

    def __init__(self, model_path="models/model_2.keras"):
        """
        Carrega o modelo treinado no Tensorflow.

        Parameters
        ----------
        model_path : str
            Caminho para o arquivo .keras do modelo.
        """

        self.model = load_model(model_path)

    def predict(self, image):
        """
        Realiza a predição do dígito.

        Parameters
        ----------
        image : np.ndarray
            Tensor de entrada no formato (1, 28, 28, 1).

        Returns
        -------
        digit : int
            Dígito reconhecido.

        confidence : float
            Probabilidade do dígito reconhecido.

        probabilities : np.ndarray
            Vetor com as probabilidades das 10 classes.
        """

        # Verifica o formato esperado
        if image.shape != (1, 28, 28, 1):
            raise ValueError(
                f"Formato inválido: {image.shape}. "
                "Esperado: (1, 28, 28, 1)."
            )

        # Realiza o reconhecimento
        probabilities = self.model.predict(image, verbose=0)[0]

        digit = int(np.argmax(probabilities))
        confidence = float(np.max(probabilities))

        return digit, confidence, probabilities