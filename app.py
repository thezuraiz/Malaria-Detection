import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

st.title("🩸 Malaria Cell Image Classification")
st.write("Upload a blood cell image to check if it’s **Parasitized** or **Uninfected**.")

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("malaria_cnn_model.h5")
    return model

model = load_model()

uploaded_file = st.file_uploader("Choose a cell image...", type=["jpg", "jpeg", "png"])

def preprocess(img):
    img = img.resize((128, 128))
    img_array = np.array(img)
    img_array = img_array.astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_container_width=True)

    st.write("🔍 Classifying...")
    img_array = preprocess(img)
    prediction = model.predict(img_array)
    result = "🦠 Parasitized" if prediction[0][0] > 0.5 else "✅ Uninfected"

    st.subheader(f"Prediction: {result}")
    st.write(f"Confidence: {prediction[0][0]*100:.2f}%")
