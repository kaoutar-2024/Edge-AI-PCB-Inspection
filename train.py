"""Train a reproducible CNN for the synthetic PCB inspection benchmark."""
from pathlib import Path
import tensorflow as tf
import tf2onnx

tf.keras.utils.set_random_seed(42)
data = Path("data")
train = tf.keras.utils.image_dataset_from_directory(data/"train", image_size=(96,96), batch_size=16, seed=42)
classes = train.class_names
val = tf.keras.utils.image_dataset_from_directory(data/"val", image_size=(96,96), batch_size=16, shuffle=False)
assert classes == val.class_names
model = tf.keras.Sequential([
    tf.keras.Input((96,96,3)),
    tf.keras.layers.Rescaling(1./255),
    tf.keras.layers.Conv2D(16,3,padding="same",activation="relu"),
    tf.keras.layers.Conv2D(16,3,padding="same",activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(32,3,padding="same",activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64,3,padding="same",activation="relu"),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64,activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(len(classes),activation="softmax")
])
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),loss="sparse_categorical_crossentropy",metrics=["accuracy"])
model.fit(train,validation_data=val,epochs=35,callbacks=[
    tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=8,restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",patience=3,factor=0.5)
])
Path("models").mkdir(exist_ok=True)
Path("models/classes.txt").write_text("\n".join(classes))
tf2onnx.convert.from_keras(model,input_signature=(tf.TensorSpec((None,96,96,3),tf.float32,name="image"),),opset=13,output_path="models/pcb.onnx")
