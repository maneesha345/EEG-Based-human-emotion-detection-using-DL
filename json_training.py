import json
import numpy as np
import matplotlib.pyplot as plt
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from django.conf import settings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

class InitializeJsonTraining:
    def start_Jsonprocess(self):
        print('Training Started')

        # Define directories
        train_dir = os.path.join(settings.MEDIA_ROOT, 'data', 'train')
        val_dir = os.path.join(settings.MEDIA_ROOT, 'data', 'test')
        json_path = os.path.join(settings.MEDIA_ROOT, 'training_results.json')
        plot_path = os.path.join(settings.MEDIA_ROOT, 'plot.png')

        num_train = 28709
        num_val = 7178
        batch_size = 64
        num_epoch = 50

        # Data Augmentation
        train_datagen = ImageDataGenerator(rescale=1. / 255)
        val_datagen = ImageDataGenerator(rescale=1. / 255)

        train_generator = train_datagen.flow_from_directory(
            train_dir, target_size=(48, 48), batch_size=batch_size, color_mode="grayscale", class_mode='categorical')

        validation_generator = val_datagen.flow_from_directory(
            val_dir, target_size=(48, 48), batch_size=batch_size, color_mode="grayscale", class_mode='categorical')

        # Create the model
        model = Sequential([
            Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48, 48, 1)),
            Conv2D(64, kernel_size=(3, 3), activation='relu'),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),

            Conv2D(128, kernel_size=(3, 3), activation='relu'),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(128, kernel_size=(3, 3), activation='relu'),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),

            Flatten(),
            Dense(1024, activation='relu'),
            Dropout(0.5),
            Dense(7, activation='softmax')
        ])

        model.compile(loss='categorical_crossentropy', optimizer=Adam(lr=0.0001, decay=1e-6), metrics=['accuracy'])

        # Train the model
        model_info = model.fit_generator(
            train_generator, steps_per_epoch=num_train // batch_size, epochs=num_epoch,
            validation_data=validation_generator, validation_steps=num_val // batch_size)

        # Save model weights
        model.save_weights(os.path.join(settings.MEDIA_ROOT, 'DP_model.h5'))

        # Save training results in JSON
        training_results = {
            "epochs": num_epoch,
            "batch_size": batch_size,
            "train_accuracy": model_info.history['accuracy'],
            "val_accuracy": model_info.history['val_accuracy'],
            "train_loss": model_info.history['loss'],
            "val_loss": model_info.history['val_loss'],
            "plot_path": plot_path
        }

        with open(json_path, 'w') as json_file:
            json.dump(training_results, json_file, indent=4)

        # Generate and save accuracy/loss plot
        self.plot_model_history(model_info, plot_path)

        print(f"Training results saved to {json_path}")

    def plot_model_history(self, model_history, save_path):
        """Plot Accuracy and Loss curves and save as an image."""
        fig, axs = plt.subplots(1, 2, figsize=(15, 5))

        # Accuracy
        axs[0].plot(model_history.history['accuracy'], label="Train Accuracy")
        axs[0].plot(model_history.history['val_accuracy'], label="Validation Accuracy")
        axs[0].set_title('Model Accuracy')
        axs[0].set_xlabel('Epochs')
        axs[0].set_ylabel('Accuracy')
        axs[0].legend()

        # Loss
        axs[1].plot(model_history.history['loss'], label="Train Loss")
        axs[1].plot(model_history.history['val_loss'], label="Validation Loss")
        axs[1].set_title('Model Loss')
        axs[1].set_xlabel('Epochs')
        axs[1].set_ylabel('Loss')
        axs[1].legend()

        # Save plot
        fig.savefig(save_path)
        plt.close(fig)
        print(f"Plot saved to {save_path}")
