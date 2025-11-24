import os
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
from django.conf import settings
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, MaxPooling2D, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def jsonbuildDeapModel():
    # Load data
    deap = os.path.join(settings.MEDIA_ROOT, 'deapData.csv')
    x = pd.read_csv(deap, low_memory=False)

    y = x.values[:, 0]
    pixels = x.values[:, 1]

    # Prepare pixel data
    X = np.zeros((pixels.shape[0], 48 * 48))

    for ix in range(X.shape[0]):
        p = pixels[ix].split(' ')
        for iy in range(X.shape[1]):
            X[ix, iy] = int(p[iy])

    # Normalize pixel values
    X = X / 255

    # Split data into training and testing
    X_train = X[0:30000, :]
    Y_train = y[0:30000]

    X_test = X[30000:32300, :]
    Y_test = y[30000:32300]

    # Reshape for the model
    X_train = X_train.reshape((X_train.shape[0], 48, 48, 1))
    X_test = X_test.reshape((X_test.shape[0], 48, 48, 1))

    # Convert labels to categorical
    Y_train = to_categorical(Y_train)
    Y_test = to_categorical(Y_test)

    # Data Augmentation
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
    )
    
    datagen.fit(X_train)
    
    # Build the model
    model = Sequential()
    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu', input_shape=(48, 48, 1)))
    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.2))

    model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.22))

    model.add(Flatten())
    model.add(Dense(512, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(7, activation='softmax'))

    model.compile(loss='categorical_crossentropy',
                  optimizer=Adam(lr=0.001),
                  metrics=['acc'])

    # Train the model
    history = model.fit(X_train, Y_train,
                        batch_size=64,
                        validation_data=(X_test, Y_test),
                        epochs=2,
                        shuffle=True,
                        verbose=2)

    # Save accuracy and loss plots
    accuracy_plot_path = os.path.join(settings.MEDIA_ROOT, 'accuracy_plot.png')
    loss_plot_path = os.path.join(settings.MEDIA_ROOT, 'loss_plot.png')

    # Accuracy plot
    plt.plot(history.history['acc'])
    plt.plot(history.history['val_acc'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Test'], loc='upper left')
    plt.savefig(accuracy_plot_path)
    plt.close()

    # Loss plot
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Test'], loc='upper left')
    plt.savefig(loss_plot_path)
    plt.close()

    # Save history and plot paths to JSON
    history_dict = history.history  # Contains 'acc', 'val_acc', 'loss', 'val_loss'
    history_dict['accuracy_plot'] = 'accuracy_plot.png'  # Path to accuracy plot
    history_dict['loss_plot'] = 'loss_plot.png'  # Path to loss plot

    history_json_path = os.path.join(settings.MEDIA_ROOT, 'deap_training_history.json')

    with open(history_json_path, 'w') as json_file:
        json.dump(history_dict, json_file)

    print(f"Training history and plots saved to {history_json_path}")

    return history.history
