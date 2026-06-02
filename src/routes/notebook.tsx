import { createFileRoute } from "@tanstack/react-router";
import { ExternalLink, Rocket } from "lucide-react";

export const Route = createFileRoute("/notebook")({
  head: () => ({
    meta: [
      { title: "Training Notebook — PawDetect AI" },
      { name: "description", content: "The full CNN training pipeline, step by step." },
    ],
  }),
  component: Notebook,
});

const COLAB_URL = "https://colab.research.google.com/";

const sections: { emoji: string; title: string; explain: string; code: string }[] = [
  {
    emoji: "📦",
    title: "Install & Import Libraries",
    explain: "Run once. Installs TensorFlow (AI), OpenCV (images), and other tools.",
    code: `!pip install tensorflow tensorflow-datasets opencv-python-headless scikit-learn --quiet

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
print(f'🚀 GPU: {gpus[0].name}' if gpus else '⚠️  No GPU — go to Runtime → Change runtime type → GPU')`,
  },
  {
    emoji: "📂",
    title: "Load Dataset",
    explain: "Uses TensorFlow Datasets to auto-download Microsoft Cats vs Dogs — no Kaggle account needed.",
    code: `(train_raw, val_raw, test_raw), info = tfds.load(
    'cats_vs_dogs',
    split=['train[:80%]', 'train[80%:90%]', 'train[90%:]'],
    as_supervised=True,
    with_info=True
)
total = info.splits['train'].num_examples
print(f'✅ Dataset loaded! Total images: {total:,}')
print(f'Classes: {info.features["label"].names}')`,
  },
  {
    emoji: "🔍",
    title: "Explore the Data",
    explain: "Always look at your data before training! We check sample images and class balance.",
    code: `fig, axes = plt.subplots(2, 5, figsize=(15, 6))
class_names = ['Cat 🐱', 'Dog 🐶']
for i, (img, label) in enumerate(train_raw.take(10)):
    ax = axes[i // 5][i % 5]
    ax.imshow(img.numpy())
    ax.set_title(class_names[label.numpy()])
    ax.axis('off')
plt.tight_layout()
plt.show()`,
  },
  {
    emoji: "⚙️",
    title: "Preprocess & Augment Data",
    explain: "Resize all images to 150×150 and normalize pixels 0–255 → 0–1. Augmentation randomly flips and rotates training images.",
    code: `IMG_SIZE = 150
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
print('✅ Data pipelines ready!')`,
  },
  {
    emoji: "🧠",
    title: "Build the CNN Model",
    explain: "A CNN learns to recognize images in layers — from edges → shapes → patterns → features.",
    code: `model = models.Sequential([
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
model.summary()`,
  },
  {
    emoji: "⚡",
    title: "Compile & Train",
    explain: "Set learning rules (Adam optimizer, Binary Crossentropy loss) and start training. EarlyStopping stops if no improvement for 7 epochs.",
    code: `model.compile(optimizer=Adam(learning_rate=0.001),
              loss='binary_crossentropy', metrics=['accuracy'])

callbacks = [
    EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True),
    ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7)
]

history = model.fit(train_data, epochs=30,
                    validation_data=val_data, callbacks=callbacks, verbose=1)`,
  },
  {
    emoji: "📊",
    title: "Evaluate on Test Set",
    explain: "Test on images the model has never seen. Confusion matrix shows where it makes mistakes.",
    code: `y_true, y_pred_prob = [], []
for images, labels in test_data:
    preds = model.predict(images, verbose=0)
    y_pred_prob.extend(preds.flatten())
    y_true.extend(labels.numpy())

y_pred = (np.array(y_pred_prob) > 0.5).astype(int)
test_acc = np.mean(np.array(y_true) == y_pred)
print(f'🎯 Test Accuracy: {test_acc*100:.2f}%')
print(classification_report(y_true, y_pred, target_names=['Cat','Dog']))`,
  },
  {
    emoji: "🖼️",
    title: "Predict on Your Own Photo",
    explain: "Upload any cat or dog image — the model predicts with a confidence score.",
    code: `def predict_image(path, model, img_size=150):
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
    print(f'🔍 Result: {label}  —  {conf:.2f}% confident')`,
  },
  {
    emoji: "💾",
    title: "Save & Download Model",
    explain: "Save the trained model to your PC so you don't have to retrain later.",
    code: `model.save('/content/models/cat_dog_cnn_final.keras')
files.download('/content/models/cat_dog_cnn_final.keras')
files.download('/content/models/best_model.keras')
print('✅ Model saved and downloaded!')`,
  },
];

function Notebook() {
  return (
    <div className="max-w-4xl mx-auto px-6 py-16">
      <h1 className="text-4xl md:text-5xl font-extrabold text-center">Training Notebook 📓</h1>
      <p className="mt-3 text-center text-muted-foreground">The full CNN training pipeline, step by step.</p>

      <div className="glass-card mt-10 p-6 flex flex-col md:flex-row items-center justify-between gap-4">
        <div>
          <div className="text-sm text-muted-foreground">Run it yourself</div>
          <div className="font-semibold">Open the full notebook in Google Colab</div>
          <div className="text-xs text-muted-foreground mt-1">No Kaggle account needed. Dataset downloads automatically.</div>
        </div>
        <a
          href={COLAB_URL}
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-2 rounded-full px-5 py-3 font-semibold text-black"
          style={{ background: "#F9AB00" }}
        >
          <ExternalLink size={16} /> Open in Google Colab
        </a>
      </div>

      <div className="mt-10 space-y-6">
        {sections.map((s, i) => (
          <div key={i} className="glass-card p-6">
            <div className="flex items-center gap-3">
              <div className="w-9 h-9 rounded-full bg-primary text-primary-foreground flex items-center justify-center text-sm font-bold">
                {i + 1}
              </div>
              <h2 className="text-lg font-semibold">
                {s.emoji} {s.title}
              </h2>
            </div>
            <div className="mt-4 rounded-lg bg-muted/60 border border-border p-4 text-sm text-muted-foreground">
              <span className="font-medium text-foreground">Simple Explanation:</span> {s.explain}
            </div>
            <pre className="mt-4 rounded-lg bg-black/60 border border-border p-4 overflow-x-auto text-[12.5px] leading-relaxed">
              <code className="text-slate-100 font-mono whitespace-pre">{s.code}</code>
            </pre>
          </div>
        ))}
      </div>

      <a
        href={COLAB_URL}
        target="_blank"
        rel="noreferrer"
        className="fixed bottom-6 right-6 inline-flex items-center gap-2 rounded-full px-5 py-3 font-semibold text-black shadow-2xl shadow-black/40 hover:-translate-y-0.5 transition-transform z-50"
        style={{ background: "#F9AB00" }}
      >
        <Rocket size={16} /> Open in Colab 🚀
      </a>
    </div>
  );
}
