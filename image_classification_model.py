import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt
import numpy as np


def load_data():
    (X_train, y_train), (X_test, y_test) = datasets.cifar10.load_data()

    # reshape labels from (n,1) → (n,)
    y_train = y_train.reshape(-1,)
    y_test = y_test.reshape(-1,)

    return X_train, y_train, X_test, y_test


def normalize_data(X_train, X_test):
    return X_train / 255.0, X_test / 255.0


classes = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def plot_sample(X, y, index):
    plt.figure(figsize=(10, 3))
    plt.imshow(X[index])
    plt.xlabel(classes[y[index]])
    plt.xticks([])
    plt.yticks([])
    plt.show()


def build_ann():
    model = models.Sequential([
        layers.Flatten(input_shape=(32, 32, 3)),
        layers.Dense(3000, activation='relu'),
        layers.Dense(1000, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='SGD',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def build_cnn():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def main():
    X_train, y_train, X_test, y_test = load_data()
    X_train, X_test = normalize_data(X_train, X_test)

    # ann model - baseline for comparison
    ann = build_ann()
    ann.fit(X_train, y_train, epochs=5)

    # cnn model - main model for image classification
    cnn = build_cnn()
    cnn.fit(X_train, y_train, epochs=10)

    # evaluation
    cnn.evaluate(X_test, y_test)

    # predictions
    y_pred = cnn.predict(X_test)
    y_classes = [np.argmax(element) for element in y_pred]

    print("First 5 predictions:", y_classes[:5])
    print("First 5 true labels:", y_test[:5])

    # sample prediction visualisation
    plot_sample(X_test, y_test, 1)


if __name__ == "__main__":
    main()