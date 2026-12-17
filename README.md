# PawDetect AI

🐱🐶 Lovable Prompt — Cat vs Dog CNN Classifier Website

Copy everything below this line and paste it into Lovable's prompt box.

PROMPT START

Build a modern, beautiful full-stack web app called "PawDetect AI" — a Cat vs Dog image classifier powered by a CNN model trained in Google Colab.

🎨 Design & Branding

App name: PawDetect AI

Tagline: "Upload a photo. Our AI decides — Cat or Dog."

Color scheme: Deep navy #0f172a background, white cards, accent colors #6366f1 (purple) for cats and #f97316 (orange) for dogs

Font: Use Inter from Google Fonts

Style: Clean, modern, card-based layout. Dark theme. Rounded corners everywhere. Subtle glassmorphism on cards.

Icons: Use emoji (🐱🐶) and lucide-react icons

📄 Pages & Routing

Build 4 pages using React Router:

1. / — Home / Landing Page

Hero section with large title "PawDetect AI 🐾", tagline, and a big "Try It Now →" button linking to /predict

Feature cards section with 3 cards:

🧠 "Deep Learning CNN" — Trained on 23,000 images

⚡ "Instant Results" — Get predictions in under a second

📊 "Confidence Score" — See exactly how sure the AI is

How It Works section with 3 steps: Upload → AI Analyzes → Get Result

Footer with project info

2. /predict — Image Prediction Page (Main Feature)

Drag-and-drop image upload zone with dashed border. Also a regular "Choose File" button. Accept jpg/png/webp.

On image upload: show image preview

A big "Classify Image 🔍" button

Result card (shown after prediction) with:

Large emoji (🐱 or 🐶)

Predicted class name in large bold text ("Cat" or "Dog")

Confidence percentage (e.g. "94.2% confident")

Horizontal confidence bar: left side blue for Cat %, right side orange for Dog %

A "Try Another Image" button to reset

Mock the prediction: when user clicks Classify, wait 1.5 seconds (show a loading spinner that says "AI is thinking..."), then randomly return either Cat (with confidence 75–99%) or Dog (with confidence 75–99%). Make sure the displayed image influences which label shows (show the right label for visual consistency — just pick randomly but make it feel real).

Note below the result: "Powered by a CNN model trained on Microsoft's Cats vs Dogs dataset via Google Colab"

3. /about — About the Model Page

Page title: "About the Model"

Section 1 — Dataset: Microsoft Cats vs Dogs dataset, 23,262 images, 80/10/10 train/val/test split, loaded via TensorFlow Datasets (no Kaggle needed)

Section 2 — Architecture: Show a visual CNN pipeline as a horizontal flow diagram using styled divs: Input (150×150) → Conv(32)+Pool → Conv(64)+Pool → Conv(128)+Pool → Conv(256)+Pool → Flatten → Dropout(50%) → Dense(512) → Output (Cat/Dog) Each box styled with a colored border and label

Section 3 — Training: Optimizer Adam, Loss Binary Crossentropy, Max 30 epochs, EarlyStopping patience=7, ReduceLROnPlateau

Section 4 — Results: Show mock stats in a 2×2 grid of stat cards: Test Accuracy ~92%, Parameters ~2.5M, Training Images 18,600, Epochs ~15

Section 5 — Tech Stack: TensorFlow/Keras, OpenCV, scikit-learn, Google Colab T4 GPU

4. /notebook — Google Colab Notebook Page (Backend / Developer Page)

Page title: "Training Notebook 📓"

Subtitle: "The full CNN training pipeline, step by step"

A prominent banner at the top: "Open in Google Colab" button (orange button, with the Colab logo color #F9AB00) linking to: https://colab.research.google.com/ (placeholder — user will replace with their actual Colab link)

Below the button, a note: "No Kaggle account needed. Dataset downloads automatically."

Then render the full notebook as styled HTML sections. Each section is a card with:

Section number badge (colored circle)

Section title and emoji

A light-gray explanation box (the "Simple Explanation" text)

A dark code block with syntax-highlighted Python code

Render ALL 9 sections of the notebook as static styled cards:

Section 1 — 📦 Install & Import Libraries Explanation: Run once. Installs TensorFlow (AI), OpenCV (images), and other tools.

!pip install tensorflow tensorflow-datasets opencv-python-headless scikit-learn --quiet

import os, cv2, warnings
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds
import seaborn as sns
warnings.filterwarnings('ignore')

from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
from google.colab import files

gpus = tf.config.list_physical_devices('GPU')
print('✅ Libraries ready!')
print(f'🚀 GPU: {gpus[0].name}' if gpus else '⚠️  No GPU — go to Runtime → Change runtime type → GPU')


Section 2 — 📂 Load Dataset Explanation: Uses TensorFlow Datasets to auto-download Microsoft Cats vs Dogs — no Kaggle account needed.

(train_raw, val_raw, test_raw), info = tfds.load(
    'cats_vs_dogs',
    split=['train[:80%]', 'train[80%:90%]', 'train[90%:]'],
    as_supervised=True,
    with_info=True
)
total = info.splits['train'].num_examples
print(f'✅ Dataset loaded! Total images: {total:,}')
print(f'Classes: {info.features["label"].names}')


Section 3 — 🔍 Explore the Data Explanation: Always look at your data before training! We check sample images and class balance.

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
class_names = ['Cat 🐱', 'Dog 🐶']
for i, (img, label) in enumerate(train_raw.take(10)):
    ax = axes[i // 5][i % 5]
    ax.imshow(img.numpy())
    ax.set_title(class_names[label.numpy()])
    ax.axis('off')
plt.tight_layout()
plt.show()


Section 4 — ⚙️ Preprocess & Augment Data Explanation: Resize all images to 150×150 and normalize pixels 0–255 → 0–1. Augmentation randomly flips and rotates training images.

IMG_SIZE = 150
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

def preprocess(image, label):
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

def augment(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.1)
    return image, label

train_data = (train_raw.map(preprocess).map(augment)
              .shuffle(1000).batch(BATCH_SIZE).prefetch(AUTOTUNE))
val_data   = val_raw.map(preprocess).batch(BATCH_SIZE).prefetch(AUTOTUNE)
test_data  = test_raw.map(preprocess).batch(BATCH_SIZE).prefetch(AUTOTUNE)
print('✅ Data pipelines ready!')


Section 5 — 🧠 Build the CNN Model Explanation: A CNN learns to recognize images in layers — from edges → shapes → patterns → features.

model = models.Sequential([
    layers.Conv2D(32,  (3,3), activation='relu', input_shape=(150,150,3)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64,  (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(256, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
], name='CatDog_CNN')
model.summary()


Section 6 — ⚡ Compile & Train Explanation: Set learning rules (Adam optimizer, Binary Crossentropy loss) and start training. EarlyStopping stops if no improvement for 7 epochs.

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='binary_crossentropy', metrics=['accuracy'])

callbacks = [
    EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True),
    ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7)
]

history = model.fit(train_data, epochs=30,
                    validation_data=val_data, callbacks=callbacks, verbose=1)


Section 7 — 📊 Evaluate on Test Set Explanation: Test on images the model has never seen. Confusion matrix shows where it makes mistakes.

y_true, y_pred_prob = [], []
for images, labels in test_data:
    preds = model.predict(images, verbose=0)
    y_pred_prob.extend(preds.flatten())
    y_true.extend(labels.numpy())

y_pred = (np.array(y_pred_prob) > 0.5).astype(int)
test_acc = np.mean(np.array(y_true) == y_pred)
print(f'🎯 Test Accuracy: {test_acc*100:.2f}%')
print(classification_report(y_true, y_pred, target_names=['Cat','Dog']))


Section 8 — 🖼️ Predict on Your Own Photo Explanation: Upload any cat or dog image — the model predicts with a confidence score.

def predict_image(path, model, img_size=150):
    img = cv2.imread(path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (img_size, img_size)).astype('float32') / 255.0
    prob = model.predict(np.expand_dims(img_resized, 0), verbose=0)[0][0]
    label = 'Dog 🐶' if prob > 0.5 else 'Cat 🐱'
    conf  = (prob if prob > 0.5 else 1 - prob) * 100
    return label, conf

uploaded = files.upload()
for fname, data in uploaded.items():
    path = f'/content/{fname}'
    with open(path, 'wb') as f: f.write(data)
    label, conf = predict_image(path, model)
    print(f'🔍 Result: {label}  —  {conf:.2f}% confident')


Section 9 — 💾 Save & Download Model Explanation: Save the trained model to your PC so you don't have to retrain later.

model.save('/content/models/cat_dog_cnn_final.keras')
files.download('/content/models/cat_dog_cnn_final.keras')
files.download('/content/models/best_model.keras')
print('✅ Model saved and downloaded!')


🧭 Navigation

Sticky top navbar with: logo "🐾 PawDetect AI" on the left, nav links (Home, Try It, About, Notebook) on the right

Active link highlighted with purple underline

Mobile hamburger menu

🛠️ Tech Stack (all frontend, no backend server needed)

React + React Router v6

Tailwind CSS

lucide-react for icons

All state managed with useState/useEffect

No external API calls needed — prediction is mocked client-side

✅ Extra Details

Fully responsive (mobile + desktop)

Smooth page transitions

Loading states on the predict button

The /notebook page should have a sticky "Open in Colab" floating button at the bottom right corner of the screen (orange, with a rocket emoji 🚀)

Add a small footer on every page: "Built with TensorFlow & Google Colab • Final Year Project"

PROMPT END

This project was built with [Lovable](https://lovable.dev).

**Live app**: https://furry-classifier.lovable.app

## Build with Lovable

Continue developing this project in the [Lovable editor](https://lovable.dev/projects/384e690e-29f4-4ae3-bfb6-7b8cddcb1503).

- **Ship faster**: describe what you want to build and Lovable handles the code.
- **Stay in sync**: every change made in Lovable is committed straight to this repository.
- **Full ownership**: this code is yours. Push to `main` on GitHub and your changes sync back into Lovable, ready for your next prompt.

## Development

Prefer working locally? You need Node.js and npm — [install with nvm](https://github.com/nvm-sh/nvm#installing-and-updating).

```sh
git clone <this-repository-url>
cd <repository-name>
npm i
npm run dev
```
