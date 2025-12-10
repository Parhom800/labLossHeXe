import numpy as np
from keras import models, layers

# --- Синтетические данные ---
np.random.seed(42)
N = 1000        # количество примеров
D = 100         # размерность входа
C = 10          # количество классов

x_train = np.random.rand(N, D).astype('float32')
y_train = np.random.randint(0, C, size=(N,))
# one-hot вручную
y_train_onehot = np.eye(C)[y_train]

batch_size = 32

# --- Функция для построения модели ---
def build_model(init):
    model = models.Sequential([
        layers.Dense(64, kernel_initializer=init, activation='relu', input_shape=(D,)),
        layers.Dense(C, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy')
    return model

# --- Обучение и сбор batch-loss ---
def train_and_collect(init):
    losses = []
    class LossHistoryCallback(models.callbacks.Callback):
        def on_batch_end(self, batch, logs=None):
            losses.append(logs['loss'])
    model = build_model(init)
    model.fit(x_train, y_train_onehot,
              epochs=2,
              batch_size=batch_size,
              verbose=0,
              callbacks=[LossHistoryCallback()])
    return losses

# --- Запуск для Xavier и He ---
losses_xavier = train_and_collect('glorot_uniform')
losses_he = train_and_collect('he_normal')

# --- Анализ первых 10 batch ---
def slope_stats(losses):
    first10 = losses[:10]
    diffs = [first10[i+1] - first10[i] for i in range(9)]
    slope_avg = np.mean(diffs)
    # линейная регрессия
    xs = np.arange(1, 11)
    ys = np.array(first10)
    slope_lr = np.cov(xs, ys, bias=True)[0,1] / np.var(xs)
    return slope_avg, slope_lr, first10

sx_avg, sx_lr, l10x = slope_stats(losses_xavier)
sh_avg, sh_lr, l10h = slope_stats(losses_he)

print("Xavier (glorot_uniform):")
print("  First 10 batch losses:", np.round(l10x, 4))
print("  Avg slope:", round(sx_avg, 6), " LR slope:", round(sx_lr, 6))

print("\nHe (he_normal):")
print("  First 10 batch losses:", np.round(l10h, 4))
print("  Avg slope:", round(sh_avg, 6), " LR slope:", round(sh_lr, 6))
