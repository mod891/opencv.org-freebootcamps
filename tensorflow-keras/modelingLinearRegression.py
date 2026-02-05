import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Activation
from tensorflow.keras.datasets import boston_housing
from tensorflow.keras import layers

import tensorflow as tf
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("TkAgg")

SEED_VALUE = 70

# Fix seed to make training deterministic.
np.random.seed(SEED_VALUE)
tf.random.set_seed(SEED_VALUE)


# 1 Dataset Exploration
#   1.1 Load the Boston housing dataset.


# Keras provides the load_data() function to load this dataset. Datasets are typically partitioned into train, and test components
(X_train, y_train), (X_test, y_test) = boston_housing.load_data()

print(X_train.shape)
print("\n")
print("Input features: ", X_train[0])
print("\n")
print("Output target: ", y_train[0])

#   1.2 Extract Features from the Dataset

boston_features = {
    "Average Number of Rooms": 5,
}

X_train_1d = X_train[:, boston_features["Average Number of Rooms"]]
print(X_train_1d.shape)

X_test_1d = X_test[:, boston_features["Average Number of Rooms"]]


#   1.3 Plot the Features
#   Here we plot the median price of a home vs. the single feature ('Average Number of Rooms').

plt.figure(figsize=(15, 5))
plt.xlabel("Average Number of Rooms")
plt.ylabel("Median Price [$K]")
plt.grid("on")
plt.scatter(X_train_1d[:], y_train, color="green", alpha=0.5)
#plt.show()

# 2 Linear Regression Model

"""
# 4  Modeling a Neural Network in Keras
  The details associated with training a neural network follow this workflow: 

    1 Build/Define a network model using predefined layers in Keras.
    2 Compile the model with model.compile()
    3 Train the model with model.fit()
    4 Predict the output model.predict()
"""
#   4.1 Define the Keras Model
model = Sequential()
# define model consisting of a single neuron
model.add(Dense(units=1, input_shape=(1,)))

# display a summary of the model architecture
model.summary()

#   4.2 Compile the Model
model.compile(optimizer=tf.keras.optimizers.RMSprop(learning_rate=0.005), loss="mse")


#   4.3 Train the Model


history = model.fit(
    X_train_1d,
    y_train,
    batch_size=16,
    epochs=101,
    validation_split=0.3,
)

#   4.4 Plot the Training Results

def plot_loss(history,show):
    plt.figure(figsize=(20,5))
    plt.plot(history.history['loss'], 'g', label='Training Loss')
    plt.plot(history.history['val_loss'], 'b', label='Validation Loss')
    plt.xlim([0, 100])
    plt.ylim([0, 300])
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    if show == True:
        plt.show()
    else:
        plt.savefig('plot_loss.png')
        
plot_loss(history,True)


#   4.4 Make Predictions using the Model
#    We can now use the predict() method in Keras to make a single prediction.

# Predict the median price of a home with [3, 4, 5, 6, 7] rooms.
x = np.array([3, 4, 5, 6, 7])
y_pred = model.predict(x)
for idx in range(len(x)):
    predicted_price = y_pred[idx].item()
    print(f"Predicted price of a home with {x[idx]} rooms: ${int(predicted_price * 10) / 10}K")
    
    
#   4.5 Plot the Model and the Data    
# Generate feature data that spans the range of interest for the independent variable.
x = np.linspace(3, 9, 10)

# Use the model to predict the dependent variable.
y = model.predict(x)    


def plot_data(x_data, y_data, x, y, show, title=None, ):

    plt.figure(figsize=(15,5))
    plt.scatter(x_data, y_data, label='Ground Truth', color='green', alpha=0.5)
    plt.plot(x, y, color='k', label='Model Predictions')
    plt.xlim([3,9])
    plt.ylim([0,60])
    plt.xlabel('Average Number of Rooms')
    plt.ylabel('Price [$K]')
    plt.title(title)
    plt.grid(True)
    plt.legend()
    if show == True:
        plt.show()
    else:
        plt.savefig('plot_loss.png')
        

plot_data(X_train_1d, y_train, x, y, True, title='Training Dataset',)    


