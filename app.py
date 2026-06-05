
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model(
    "/content/drive/MyDrive/DL_projects/potato_disease_model.h5"
)

classes = [
    "Early Blight",
    "Late Blight",
    "Healthy"
]

st.title("Potato Leaf Disease Detection Using CNN")

uploaded_file = st.file_uploader(
    "Upload Potato Leaf Image",
    type=["jpg","jpeg","png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image)

    img = image.resize((128,128))
    img = np.array(img)

    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    pred_class = np.argmax(prediction)

    confidence = np.max(prediction)*100

    st.success(
        f"Prediction: {classes[pred_class]}"
    )

    st.info(
        f"Confidence: {confidence:.2f}%"
    )
