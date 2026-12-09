import numpy as np
import tensorflow as tf
from tensorflow import keras
import gradio as gr

model = keras.models.load_model("models/vegetable_cnn.keras")

class_names = ['Bean', 'Bitter_Gourd', 'Bottle_Gourd', 'Brinjal', 'Broccoli',
               'Cabbage', 'Capsicum', 'Carrot', 'Cauliflower', 'Cucumber',
               'Papaya', 'Potato', 'Pumpkin', 'Radish', 'Tomato']

def predict(image):
    image = tf.image.resize(image, (224, 224))
    image = image / 255.0
    image = np.expand_dims(image, axis=0)

    prob = model.predict(image)[0]

    return {class_names[i]: float(prob[i]) for i in range(len(class_names))}
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(),
    outputs=gr.Label(num_top_classes=3),
    title="Vegetable Image Classifier",
    description="Upload a photo of a vegetable and the CNN model will predict its type (15 classes)."
)

demo.launch()