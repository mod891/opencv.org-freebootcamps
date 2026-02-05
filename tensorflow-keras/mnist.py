"""
    Modeling Linear Regression
"""

import random
import matplotlib.pyplot as plot
import matplotlib
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout

from tensorflow.keras.datasets import mnist, fashion_mnist

from tensorflow.keras.utils import to_categorical
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

plot.rcParams["axes.titlesize"] = 16
plot.rcParams["axes.labelsize"] = 24
plot.rcParams["image.cmap"] = "gray"


SEED_VALUE = 79

random.seed(SEED_VALUE)
np.random.seed(SEED_VALUE)
tf.random.set_seed(SEED_VALUE)

# Load and Split the MNIST Dataset
(x_train_all, y_train_all), (x_test, y_test) = mnist.load_data()

x_valid = x_train_all[:10000]
x_train = x_train_all[10000:]

y_valid = y_train_all[:10000]
y_train = y_train_all[10000:]

print(x_train.shape)
print(x_valid.shape)
print(x_test.shape)

# spd-say -y es-419+klatt3 "hola soy modulo 1"

