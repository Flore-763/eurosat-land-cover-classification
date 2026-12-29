from pathlib import Path
import tensorflow as tf
import keras

from src import dl_models

model_path = Path("models/dl/resnet50.keras")

print("TensorFlow :", tf.__version__)
print("Keras :", keras.__version__)
print("Modèle trouvé :", model_path.exists())

if not model_path.exists():
    raise FileNotFoundError(model_path)

model = keras.models.load_model(
    model_path,
    compile=False,
    custom_objects={
        "PretraitementResNet": dl_models.PretraitementResNet,
        "eurosat>PretraitementResNet": dl_models.PretraitementResNet,
    }
)

print("Modèle chargé avec succès !")
model.summary()