
import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Load or create model
@st.cache_resource
def get_model():
    try:
        return tf.keras.models.load_model('xray_model.hdf5')
    except:
        # Create new model if saved model not found
        model = tf.keras.Sequential([
            tf.keras.layers.Rescaling(1./255, input_shape=(180, 180, 3)),
            tf.keras.layers.Conv2D(16, 3, padding='same', activation='relu'),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(2)
        ])
        model.compile(optimizer='adam',
                     loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                     metrics=['accuracy'])
        return model

st.title("🫁 Pneumonia X-Ray Classifier")

uploaded_file = st.file_uploader("Upload X-Ray Image", type=['png', 'jpg', 'jpeg'])

if uploaded_file:
    image = Image.open(uploaded_file).resize((180, 180))
    st.image(image, width=300)
    
    if st.button("Classify"):
        model = get_model()
        img_array = tf.keras.utils.img_to_array(image)
        img_array = tf.expand_dims(img_array, 0)
        
        prediction = model.predict(img_array)
        score = tf.nn.softmax(prediction[0])
        
        classes = ['Normal', 'Pneumonia']
        result = classes[np.argmax(score)]
        confidence = 100 * np.max(score)
        
        if result == 'Pneumonia':
            st.error(f"🚨 {result} detected ({confidence:.1f}%)")
        else:
            st.success(f"✅ {result} ({confidence:.1f}%)")
