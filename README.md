# Reconhecimento de Dígitos

Aplicação desenvolvida em Python para reconhecimento de dígitos utilizando uma rede neural, com interface para desenho e classificação dos dígitos.

## Funcionalidades:
* Desenhar um dígito manualmente;
* Limpar o quadro;
* Pré-processa o dígito desenhado no quadro;
* Realiza o reconhecimento utilizando a rede neural;
* Exibe a probabilidade de cada dígito;
* Apresenta o dígito com maior probabilidade como resultado

## Arquitetura do projeto:

````models```` -> Pasta com o modelo da rede neural ``model.keras``utilizada e o arquivo ```createModel.py``` que cria e salva a rede utilizando o tensorflow.

``main.py`` -> Inicialização da aplicação.

``gui.py``-> Interface Gráfica.

``predictor.py``-> Pré-processamento das imagens.

``preprocess.py``-> Comunicação com o modelo e a realização do reconhecimento.

``digito_usuario.png``-> Imagem em menor resolução do dígito desenhado pelo usuário. 

## Bibliotecas utilizadas e suas versões

* Tensorflow 2.21.0
* NumPy 2.5.2
* Customtkinter 6.0.0
* Pillow 12.3.0

## Instalação

Clone este repositório

``
git clone https://github.com/amorimvini23/digit-recon
``

Vá para a pasta da aplicação

``
cd digit-recon
``

Crie um ambiente virtual Python

``
python -m venv venv
``

Ative o ambiente virtual Python

``venv/Scripts/activate``


Atualização do pip e instalação das bibliotecas

``python -m pip install --upgrade pip``

``pip install -r requirements.txt``


## Execução
``python main.py``

## Limitações

* O modelo foi treinado utilizando o MNIST
* Dígito desenhado pelo usuário é enviado em uma resolução menor para rede
* O desempenho pode variar conforme espessura, posição e escala do dígito
* O modelo foi desenvolvido especificamente para classificação de dígitos de 0 a 9
* Não há suporte para múltiplos dígitos simultaneamente

## Licença

MIT License

## Autor

Vinicius A. Santos - https://www.linkedin.com/feed/