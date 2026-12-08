import tensorflow as tf
from pathlib import Path
import tf2onnx
data = Path("data")
train = tf.keras.utils.image_dataset_from_directory(data/"train",image_size=(96,96),batch_size=16)
classes = train.class_names
val = tf.keras.utils.image_dataset_from_directory(data/"val",image_size=(96,96),batch_size=16)
assert classes == val.class_names
model = tf.keras.Sequential([tf.keras.Input((96,96,3)),tf.keras.layers.Rescaling(1./255),tf.keras.layers.Conv2D(16,3,activation="relu"),tf.keras.layers.MaxPooling2D(),tf.keras.layers.Conv2D(32,3,activation="relu"),tf.keras.layers.GlobalAveragePooling2D(),tf.keras.layers.Dense(len(classes),activation="softmax")])
model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
model.fit(train,validation_data=val,epochs=10)
Path("models").mkdir(exist_ok=True)
Path("models/classes.txt").write_text("\n".join(classes))
tf2onnx.convert.from_keras(model,input_signature=(tf.TensorSpec((None,96,96,3),tf.float32,name="image"),),opset=13,output_path="models/pcb.onnx")
