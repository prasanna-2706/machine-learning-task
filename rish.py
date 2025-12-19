import tensorflow as tf
import numpy as np
from PIL import Image

# Suppress TensorFlow eager execution warnings
tf.compat.v1.disable_eager_execution()
def load_and_process_image(path, size=(400, 400)):
    """Loads an image, resizes it, and formats it for VGG19."""
    img = Image.open(path)
    img = img.resize(size)
    img = np.array(img, dtype='float32')
    # Add a batch dimension and preprocess for VGG
    img = np.expand_dims(img, axis=0)
    img = tf.keras.applications.vgg19.preprocess_input(img)
    return img
def get_model():
    """Builds VGG19 model and returns outputs for style and content layers."""
    vgg = tf.keras.applications.VGG19(include_top=False, weights='imagenet')
    vgg.trainable = False

    style_layers = ['block1_conv1', 'block2_conv1', 'block3_conv1', 'block4_conv1', 'block5_conv1']
    content_layer = 'block5_conv2'

    style_outputs = [vgg.get_layer(name).output for name in style_layers]
    content_output = vgg.get_layer(content_layer).output
    
    model_outputs = style_outputs + [content_output]
    return tf.keras.models.Model(vgg.input, model_outputs)

def content_loss(base_content, target):
    """Calculates content loss."""
    return tf.reduce_mean(tf.square(base_content - target))

def gram_matrix(input_tensor):
    """Calculates the Gram matrix of a tensor."""
    result = tf.linalg.einsum('bijc,bijd->bcd', input_tensor, input_tensor)
    input_shape = tf.shape(input_tensor)
    num_locations = tf.cast(input_shape[1] * input_shape[2], tf.float32)
    return result / num_locations

def style_loss(base_style, gram_target):
    """Calculates style loss using Gram matrices."""
    gram_base = gram_matrix(base_style)
    return tf.reduce_mean(tf.square(gram_base - gram_target))
# --- Main Execution ---

# 1. Set paths and load images
content_path = 'E:\\ferrari.jpg'
style_path = 'E:\\f1car.jpg'

content_image = load_and_process_image(content_path)
style_image = load_and_process_image(style_path)
generated_image = tf.Variable(load_and_process_image(content_path)) # Start with the content image

# 2. Build the model
model = get_model()

# 3. Get style and content features from the base images
style_outputs = model(style_image)
content_outputs = model(content_image)

# Pre-calculate target Gram matrices for style
target_style_features = [gram_matrix(style_feature) for style_feature in style_outputs[:-1]]
target_content_feature = content_outputs[-1]

# 4. Define optimizer and loss weights
optimizer = tf.compat.v1.train.AdamOptimizer(learning_rate=5.0)
content_weight = 1e3
style_weight = 1e-2

# 5. The optimization step function
def compute_loss_and_grads(image):
    with tf.GradientTape() as tape:
        outputs = model(image)
        current_style_features, current_content_feature = outputs[:-1], outputs[-1]

        # Calculate total loss
        total_style_loss = sum(style_loss(sf, tsf) for sf, tsf in zip(current_style_features, target_style_features))
        total_content_loss = content_loss(current_content_feature, target_content_feature)
        
        loss = style_weight * total_style_loss + content_weight * total_content_loss
    
    grads = tape.gradient(loss, image)
    return loss, grads

# 6. Run the training loop
epochs = 10
steps_per_epoch = 100

with tf.compat.v1.Session() as sess:
    sess.run(tf.compat.v1.global_variables_initializer())
    for i in range(epochs):
        for j in range(steps_per_epoch):
            loss, grads = compute_loss_and_grads(generated_image)
            optimizer.apply_gradients([(grads, generated_image)])
            sess.run(generated_image) # Update the image
        print(f"Epoch {i+1}, Loss: {sess.run(loss)}")

    # 7. Post-process and save the final image
    final_image = sess.run(generated_image)
    final_image = np.squeeze(final_image, axis=0)
    final_image = np.clip(final_image, 0, 255).astype('uint8')
    Image.fromarray(final_image).save('generated_image.png')

print("Style transfer complete! Image saved as generated_image.png")