import numpy as np
import matplotlib.pyplot as plt
from keras import models, layers
from keras.datasets import mnist
from keras.utils import to_categorical
from keras.callbacks import Callback

from utils import BatchLossHistory, build_model   # импорт из доп. файла

def main():
    # Загружаем данные MNIST
    (x_train, y_train), _ = mnist.load_data()
    x_train = x_train[:200].reshape((200, 28*28)).astype('float32') / 255
    y_train = to_categorical(y_train[:200])

    # Обучение с Xavier
    history_xavier = BatchLossHistory()
    model_xavier = build_model('glorot_uniform')
    model_xavier.fit(x_train, y_train, epochs=2, batch_size=32, verbose=0, callbacks=[history_xavier])

    # Обучение с He
    history_he = BatchLossHistory()
    model_he = build_model('he_uniform')
    model_he.fit(x_train, y_train, epochs=2, batch_size=32, verbose=0, callbacks=[history_he])

    # Анализ первых 10 батчей
    losses_xavier = history_xavier.batch_losses[:10]
    losses_he = history_he.batch_losses[:10]

    difference_xavier = np.diff(losses_xavier)
    difference_he = np.diff(losses_he)

    speed_xavier = np.mean(difference_xavier)
    speed_he = np.mean(difference_he)

    # Вывод результатов
    print("Loss Xavier первые 10 батчей:", losses_xavier)
    print("Loss He первые 10 батчей:", losses_he)
    print("Средняя скорость изменения loss Xavier:", speed_xavier)
    print("Средняя скорость изменения loss He:", speed_he)

    # Визуализация
    plt.figure(figsize=(8,5))
    plt.plot(range(1, 11), losses_xavier, marker='o', label='Xavier')
    plt.plot(range(1, 11), losses_he, marker='s', label='He')
    plt.xlabel('Batch')
    plt.ylabel('Loss')
    plt.title('Сравнение инициализаций Xavier и He')
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()