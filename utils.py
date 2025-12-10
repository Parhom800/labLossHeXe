from keras import models, layers
from keras.callbacks import Callback

class BatchLossHistory(Callback):
                                            
    def on_train_begin(self, logs=None):                            #сохраняем значениия loss
        self.batch_losses = []
    def on_batch_end(self, batch, logs=None):
        self.batch_losses.append(logs.get('loss'))

def build_model(init):
    
    model = models.Sequential([
        layers.Dense(128, input_shape=(784,), activation='relu',    #cоздание модели 
                     kernel_initializer=init),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy')

    return model
