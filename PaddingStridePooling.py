import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt

# Load sample image (grayscale for simplicity)
img = tf.keras.utils.get_file("elephant.jpg",
                              "https://storage.googleapis.com/download.tensorflow.org/example_images/elephant.jpg")

# Read image and resize
img = tf.io.read_file(img)
img = tf.image.decode_jpeg(img, channels=3)
img = tf.image.resize(img, [128, 128])  # Resize for demo
img = img / 255.0  # Normalize
input_image = np.expand_dims(img, axis=0)  # (1,128,128,3)

print("Original Image Shape:", input_image.shape)

# CNN Model to demonstrate padding, stride, pooling
model = models.Sequential([
    # Convolution with SAME padding
    layers.Conv2D(filters=8, kernel_size=(3,3), strides=(1,1), padding="same", activation="relu", input_shape=(128,128,3)),
    
    # Convolution with stride=2 (reduces spatial dimension)
    layers.Conv2D(filters=16, kernel_size=(3,3), strides=(2,2), padding="valid", activation="relu"),
    
    # MaxPooling layer (reduces spatial dimension further)
    layers.MaxPooling2D(pool_size=(2,2), strides=2, padding="valid")
])

# Forward pass
output = model.predict(input_image)

print("\n--- Layer Outputs ---")
for i, layer in enumerate(model.layers):
    print(f"Layer {i+1}: {layer.name}, Output Shape: {layer.output_shape}")

# Visualize original and feature maps
plt.figure(figsize=(10,4))

# Original Image
plt.subplot(1,3,1)
plt.imshow(img.numpy().astype("float32"))
plt.title("Original Image")
plt.axis("off")

# First Conv output
conv1 = models.Model(inputs=model.input, outputs=model.layers[0].output)
feature_map1 = conv1.predict(input_image)[0]

plt.subplot(1,3,2)
plt.imshow(feature_map1[:,:,0], cmap="gray")
plt.title("After Conv + Padding (same)")
plt.axis("off")

# After Pooling
pool_out = models.Model(inputs=model.input, outputs=model.layers[2].output)
feature_map2 = pool_out.predict(input_image)[0]

plt.subplot(1,3,3)
plt.imshow(feature_map2[:,:,0], cmap="gray")
plt.title("After Pooling + Stride")
plt.axis("off")

plt.show()
