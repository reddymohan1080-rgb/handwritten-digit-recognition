from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Flatten,Input
from tensorflow.keras.utils import to_categorical

def train_nn_model(x_train,y_train):
    y_train=to_categorical(y_train,10)

    model=Sequential([
        Input(shape=(28,28)),
        Flatten(),
        Dense(128,activation='relu'),
        Dense(64,activation='relu'),
        Dense(10,activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(x_train,y_train,epochs=10,batch_size=32,validation_split=0.1)
    return model