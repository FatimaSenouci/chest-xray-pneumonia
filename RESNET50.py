from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import tensorflow as tf

# Charger ResNet50 sans la couche finale, avec poids ImageNet
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))

# Ajouter nos propres couches pour la classification binaire
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Geler les poids de ResNet pour commencer
for layer in base_model.layers:
    layer.trainable = False

model.compile(optimizer=Adam(learning_rate=1e-4),
              loss='binary_crossentropy',
              metrics=['accuracy'])


# 2️⃣ Chemin vers le dataset
dataset_path = '/kaggle/input/datasets/yusufmurtaza01/chest-xray-pneumonia-balanced-dataset'

# 3️⃣ Data generators avec augmentation pour train et validation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    os.path.join(dataset_path, 'train'),
    target_size=(224,224),
    batch_size=32,
    class_mode='binary'
)
val_data = val_datagen.flow_from_directory(
    os.path.join(dataset_path, 'val'),
    target_size=(224,224),
    batch_size=32,
    class_mode='binary'
)

# 4️⃣ Définir le modèle ResNet50
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(1, activation='sigmoid')(x)
model_resnet = Model(inputs=base_model.input, outputs=predictions)

# Geler les couches de ResNet50 pour le fine-tuning initial
for layer in base_model.layers:
    layer.trainable = False

model_resnet.compile(optimizer=Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])
model_resnet.summary()

# 5️⃣ Entraîner le modèle
history = model_resnet.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

# 6️⃣ Test set (normalisé et augmenté si tu veux)
test_datagen = ImageDataGenerator(rescale=1./255)
test_data = test_datagen.flow_from_directory(
    os.path.join(dataset_path, 'test'),
    target_size=(224,224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

loss, acc = model_resnet.evaluate(test_data)
print("Test Accuracy:", acc)

# 7️⃣ Optionnel : Grad-CAM pour visualiser les zones importantes
def make_gradcam_heatmap(img_array, model, last_conv_layer_name="conv5_block3_out"):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:,0]
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# Exemple de Grad-CAM sur une image du test set
img, label = test_data[0][0][0:1], test_data[0][1][0:1]
heatmap = make_gradcam_heatmap(img, model_resnet)
plt.matshow(heatmap)
plt.title(f"True label: {label[0]}")
plt.show()