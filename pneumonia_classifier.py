import tensorflow as tf
from tensorflow.keras import layers, Sequential
import numpy as np
from PIL import Image

# Build model
model = Sequential([
    layers.Rescaling(1./255, input_shape=(180, 180, 3)),
    layers.Conv2D(16, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(2)
])

model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

def classify_xray(image_path):
    img = Image.open(image_path).resize((180, 180))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])
    
    class_names = ['Normal', 'Pneumonia']
    result = class_names[np.argmax(score)]
    confidence = 100 * np.max(score)
    
    return f"{result} ({confidence:.1f}%)"

# Usage: print(classify_xray("path_to_xray_image.jpg"))
