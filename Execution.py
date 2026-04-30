import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf

def predict_with_visuals(image_path, model_path='/content/fashion_mnist_model.keras', invert=True):
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    original_img = Image.open(image_path)
    gray_img = original_img.convert('L')
    width, height = gray_img.size
    new_size = max(width, height)
    padded_img = Image.new('L', (new_size, new_size), (0))
    padded_img.paste(gray_img, ((new_size - width) // 2, (new_size - height) // 2))
    resized_img = padded_img.resize((28, 28))
    img_array = np.array(resized_img) / 255.0

    if invert:
        img_array = 1.0 - img_array

    processed_tensor = img_array.reshape(1, 28, 28, 1)
    prediction = model.predict(processed_tensor)
    result_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(original_img)
    axes[0].set_title("1. Original RGB")
    axes[0].axis('off')

    axes[1].imshow(gray_img, cmap='gray')
    axes[1].set_title("2. Grayscale")
    axes[1].axis('off')

    axes[2].imshow(np.array(resized_img), cmap='gray')
    axes[2].set_title("3. Resized (28x28)")
    axes[2].axis('off')

    axes[3].imshow(img_array, cmap='viridis')
    axes[3].set_title("4. Model Input (Normalized)")
    axes[3].axis('off')

    plt.tight_layout()
    plt.show()

    print(f"\n" + "="*35)
    print(f" RESULT: {class_names[result_index]}")
    print(f" CONFIDENCE: {confidence:.2f}%")
    print("="*35)

path = input("Enter image path: ")
predict_with_visuals(path)