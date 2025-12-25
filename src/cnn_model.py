from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Input
from tensorflow.keras.utils import to_categorical

def train_cnn_model(x_train,y_train):
    # convert labels to categorical
    y_train=to_categorical(y_train, 10)

    #reshape input for CNN (samples, height, width, channels)
    x_train=x_train.reshape(-1,28,28,1)

    model=Sequential([
        Input(shape=(28,28,1)),

        Conv2D(32,(3,3), activation='relu'),
        MaxPooling2D((2,2)),

        Conv2D(64,(3,3), activation='relu'),
        MaxPooling2D((2,2)),

        Flatten(),
        Dense(128, activation='relu'),
        Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        x_train,
        y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.1
    )

    return model