import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import cifar10

# Class names
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

def build_model():
    model = keras.Sequential([
        # Block 1
        layers.Conv2D(32, (3,3), activation='relu', padding='same',
                      input_shape=(32,32,3)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.25),

        # Classifier
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    return model

def main():
    print("=" * 40)
    print("   IMAGE CLASSIFIER - CIFAR10")
    print("=" * 40)

    # Load data
    print("Loading CIFAR-10 dataset...")
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()

    # Normalize
    X_train = X_train.astype('float32') / 255.0
    X_test  = X_test.astype('float32') / 255.0

    # One-hot encode
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test  = keras.utils.to_categorical(y_test, 10)

    # Build model
    model = build_model()
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    # Train
    print("\nTraining model...")
    history = model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=64,
        validation_split=0.1,
        verbose=1
    )

    # Evaluate
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {accuracy:.2%}")
    print(f"Test Loss:     {loss:.4f}")

    # Sample predictions
    print("\nSample Predictions:")
    print("-" * 40)
    predictions = model.predict(X_test[:5])
    for i, pred in enumerate(predictions):
        predicted = CLASS_NAMES[np.argmax(pred)]
        actual = CLASS_NAMES[np.argmax(y_test[i])]
        confidence = np.max(pred) * 100
        print(f"Predicted: {predicted:<12} Actual: {actual:<12} Confidence: {confidence:.1f}%")

    # Save model
    model.save('image_classifier.h5')
    print("\nModel saved as image_classifier.h5")

if __name__ == "__main__":
    main()
