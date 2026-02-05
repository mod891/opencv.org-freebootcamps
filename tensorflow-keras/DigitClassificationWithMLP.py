
import random
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

from tensorflow.keras.datasets import fashion_mnist

matplotlib.use("TkAgg")

plt.rcParams["axes.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["image.cmap"] = "gray"



SEED_VALUE = 60

# Fix seed to make training deterministic.
random.seed(SEED_VALUE)
np.random.seed(SEED_VALUE)
tf.random.set_seed(SEED_VALUE)

# 1 Load and Split the MNIST Dataset

(X_train_all, y_train_all), (X_test, y_test) = mnist.load_data()

X_valid = X_train_all[:10000]
X_train = X_train_all[10000:]

y_valid = y_train_all[:10000]
y_train = y_train_all[10000:]

print(X_train.shape)
print(X_valid.shape)
print(X_test.shape)



plt.figure(figsize=(18, 5))
for i in range(3):
    plt.subplot(1, 3, i + 1)
    plt.axis(True)
    plt.imshow(X_train[i], cmap="gray")
    plt.subplots_adjust(wspace=0.2, hspace=0.2)
#plt.show()


# 2 Dataset Preprocessing

#   2.1 Input Feature Transformation and Normalization
#    normaliza la imagenes para ser tratadas como un array de 1d, con valores de 0,1 para medir intensidad del pixel
X_train = X_train.reshape((X_train.shape[0], 28 * 28))
X_train = X_train.astype("float32") / 255

X_test = X_test.reshape((X_test.shape[0], 28 * 28))
X_test = X_test.astype("float32") / 255

X_valid = X_valid.reshape((X_valid.shape[0], 28 * 28))
X_valid = X_valid.astype("float32") / 255

#   2.2 Label Encoding Options
#       2.2.1 integer encoding or  one-hot encoding,


# Load the Fashion MNIST dataset.
((X_train_fashion, y_train_fashion), (_, _)) = fashion_mnist.load_data()

# The labels in the Fashion MNIST dataset are encoded as integers.
print(y_train_fashion[0:9])


#       2.2.2 One-Hot Label Encoding
"""
https://www.tensorflow.org/api_docs/python/tf/keras/utils/to_categorical
tf.keras.utils.to_categorical

    Converts a class vector (integers) to binary class matrix.
    
    a = keras.utils.to_categorical([0, 1, 2, 3], num_classes=4)
    a=""
        1 0 0 0
        0 1 0 0
        0 0 1 0
        0 0 0 1
    ""
"""

y_train_onehot = to_categorical(y_train_fashion[0:9])
print(y_train_onehot)




# Convert integer labels to one-hot encoded vectors.
y_train = to_categorical(y_train)
y_valid = to_categorical(y_valid)
y_test  = to_categorical(y_test)

# 3 Model Architecture

    # 3.1 Deep Neural Network Architecture
    
"""
1 - Input Data: image data pre-processed from 2-D 28x28 to 1-D 784x1
2 - Hidden Layers: 2 hidden layers, contain some neurons. Each one on these layers have a non-linear activation function 
3 - Output layer: 10 neurons. 1 for class, [0,9]
4 - Dense layers: all layers fully connected 
5 - Softmax function: values from output layers are pased throught a softmax function to produce a probability score
6 - Network output: y' vector size 10 with probabilities of each output neuron. Predicting the class label require
    passing (y') through the argmax function
7 - Loss function: Cross Entropy Loss, very used in classification problems.
"""

# 4 - Model Implementation

#   4.1 - Define the Model

model = tf.keras.Sequential() # instantiation

# build
# Dos capas Dense ayudan a aprender relaciones no lineales
# 128 es un valor intermedio: ni muy pequeño ni muy grande
#   Si pones muy pocas neuronas (8, 16, 32), la red no aprende patrones complejos.
model.add(Dense(128, activation='relu', input_shape=(X_train.shape[1],)))
model.add(Dense(128, activation='relu'))
model.add(Dense(10, activation='softmax'))

# model sumary:
model.summary()
"""
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Layer (type)                         ┃ Output Shape                ┃         Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ dense (Dense)                        │ (None, 128)                 │         100,480 │ 
   (input_features × 128) + 128 = 100,480 → 100,480 – 128 biases = 100,352   → 100,352 / 128 = 784 pixeles ==
  == 128 neuronas * 784 features + 128 bias = 100,480 trainable params
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense_1 (Dense)                      │ (None, 128)                 │          16,512 │
    input(128neuronas) * 128 + 128 bias de esta capa = 16,512
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense_2 (Dense)                      │ (None, 10)                  │           1,290 │
   128*10+10 = 1290 

└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘
"""

#   4.2 - Compile the Model

#       Define the optimizer and loss function
#           Optimizer: We use RMSProp optimizer
#           Loss function: cross entropy
#           Metrics: specify accuracy as additional metric
"""
labels = 'one-hot encoding'

if labels == 'one-hot encoding':
    loss = 'categorical_crossentropy'
elif labels == 'integer encoded':
    loss = 'sparse_categorical_crossentropy'
elif binary classification == True:
    loss = 'binary_crossentropy'

"""

model.compile(
    optimizer="rmsprop",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

# 4.3 Train the Model
training_results = model.fit(
    X_train,
    y_train,
    epochs=21,
    batch_size=64,
    validation_data=(X_valid, y_valid)
)

#   4.4 Plot the Training Results
def plot_results(metrics, title=None, ylabel=None, ylim=None, metric_name=None, color=None):
    
    fig, ax = plt.subplots(figsize=(15, 4))

    if not (isinstance(metric_name, list) or isinstance(metric_name, tuple)):
        metrics = [metrics,]
        metric_name = [metric_name,]
        
    for idx, metric in enumerate(metrics):    
        ax.plot(metric, color=color[idx])
    
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xlim([0, 20])
    plt.ylim(ylim)
    # Tailor x-axis tick marks
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    plt.grid(True)
    plt.legend(metric_name)   
    plt.show()
    plt.close()
    
# The loss and accuracy metrics can be accessed from the history object returned from the fit method. 

train_loss = training_results.history["loss"]
train_acc  = training_results.history["accuracy"]
valid_loss = training_results.history["val_loss"]
valid_acc  = training_results.history["val_accuracy"]

plot_results(
    [train_loss, valid_loss],
    ylabel="Loss",
    ylim=[0.0, 0.5],
    metric_name=["Training Loss", "Validation Loss"],
    color=["g", "b"],
)

plot_results(
    [train_acc, valid_acc],
    ylabel="Accuracy",
    ylim=[0.9, 1.0],
    metric_name=["Training Accuracy", "Validation Accuracy"],
    color=["g", "b"],
)

# 5 Model Evaluation

#   5.1 Make Predictions on Sample Test Images

predictions = model.predict(X_test)
index = 0  # up to 9999
print("Ground truth for test digit: ", y_test[index])
print("\n")
print("Predictions for each class:\n")
for i in range(10):
    print("digit:", i, " probability: ", predictions[index][i])


#   5.2 Confusion Matrix

predictions = predictions
# For each sample image in the test dataset, select the class label with the highest probability.
predicted_labels = [np.argmax(i) for i in predictions]



# Convert one-hot encoded labels to integers.
y_test_integer_labels = tf.argmax(y_test, axis=1)

# Generate a confusion matrix for the test dataset.
cm = tf.math.confusion_matrix(labels=y_test_integer_labels, predictions=predicted_labels)

# Plot the confusion matrix as a heatmap.
plt.figure(figsize=[15, 8])
import seaborn as sn

sn.heatmap(cm, annot=True, fmt="d", annot_kws={"size": 14})
plt.xlabel("Predicted")
plt.ylabel("Truth")
plt.show()


