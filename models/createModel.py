import tensorflow as tf
print("Versão do TensorFlow:", tf.__version__)

mnist = tf.keras.datasets.mnist
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train = X_train / 255.0
X_test = X_test / 255.0

model = tf.keras.models.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("-------Iniciando Treinamento da Rede---------\n")
model.fit(X_train, y_train, epochs=10)
print("-------Avaliando desempenho da Rede---------\n")
model.evaluate(X_test, y_test, verbose=2)

print("-------Salvando modelo---------\n")
model.save("model_2.keras")