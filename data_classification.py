"""
================================================================================
ΤΑΞΙΝΟΜΗΣΗ ΠΝΕΥΜΟΝΙΑΣ ΑΠΟ ΑΚΤΙΝΟΓΡΑΦΙΕΣ ΘΩΡΑΚΑ ΜΕ DEEP LEARNING
================================================================================

ΔΠΜΣ Πληροφορική και Υπολογιστική Βιοϊατρική - Πανεπιστήμιο Θεσσαλίας
Ανάλυση και Εξόρυξη Δεδομένων Μεγάλης Κλίμακας στην Ιατρική και την Βιολογία

Ονοματεπώνυμο: [Συμπληρώστε]
Αριθμός Μητρώου: [Συμπληρώστε]

Dataset: COVID-19 X-ray Dataset (Kaggle)
================================================================================
"""

import numpy as np
import pandas as pd
import os
import random
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from datetime import datetime

# TensorFlow/Keras
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16, MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Scikit-learn
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_curve, auc
)

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

print("="*70)
print("🏥 ΤΑΞΙΝΟΜΗΣΗ ΠΝΕΥΜΟΝΙΑΣ ΑΠΟ ΑΚΤΙΝΟΓΡΑΦΙΕΣ ΘΩΡΑΚΑ")
print("="*70)
print(f"\n📌 TensorFlow: {tf.__version__}")


# ============================================================
# ΡΥΘΜΙΣΕΙΣ
# ============================================================

IMG_SIZE = (224, 224)
INPUT_SHAPE = (224, 224, 3)
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.0001

# Εναλλακτικές διαδρομές
POSSIBLE_PATHS = [
    r"C:\Users\VasilisTasiopoulos\Downloads\archive\xray_dataset_covid19",
    r"C:\Users\VasilisTasiopoulos\Downloads\xray_dataset_covid19",
    r"C:\Users\VasilisTasiopoulos\Downloads\covid19-xray-dataset-train-test-sets\xray_dataset_covid19",
    "xray_dataset_covid19",
    "archive/xray_dataset_covid19",
]


# ============================================================
# 1. ΕΥΡΕΣΗ DATASET
# ============================================================

print("\n" + "="*70)
print("📂 1. ΕΥΡΕΣΗ DATASET")
print("="*70)

TRAIN_DIR = None
TEST_DIR = None

for path in POSSIBLE_PATHS:
    train_path = os.path.join(path, "train")
    test_path = os.path.join(path, "test")
    if os.path.exists(train_path) and os.path.exists(test_path):
        TRAIN_DIR = train_path
        TEST_DIR = test_path
        BASE_DIR = path
        break

if TRAIN_DIR is None:
    print("❌ Δεν βρέθηκε το dataset!")
    user_path = input("📁 Εισάγαγε τη διαδρομή στο xray_dataset_covid19: ").strip().strip('"')
    TRAIN_DIR = os.path.join(user_path, "train")
    TEST_DIR = os.path.join(user_path, "test")
    if not os.path.exists(TRAIN_DIR):
        print("❌ Λάθος διαδρομή!")
        exit()

print(f"✅ Train: {TRAIN_DIR}")
print(f"✅ Test: {TEST_DIR}")


# ============================================================
# 2. ΔΙΕΡΕΥΝΗΤΙΚΗ ΑΝΑΛΥΣΗ (EDA)
# ============================================================

print("\n" + "="*70)
print("📊 2. ΔΙΕΡΕΥΝΗΤΙΚΗ ΑΝΑΛΥΣΗ ΔΕΔΟΜΕΝΩΝ (EDA)")
print("="*70)

def count_images(directory):
    counts = {}
    for cls in os.listdir(directory):
        cls_path = os.path.join(directory, cls)
        if os.path.isdir(cls_path):
            imgs = [f for f in os.listdir(cls_path) if f.lower().endswith(('.png','.jpg','.jpeg'))]
            counts[cls] = len(imgs)
    return counts

train_counts = count_images(TRAIN_DIR)
test_counts = count_images(TEST_DIR)

print("\n📋 TRAIN SET:")
for cls, cnt in train_counts.items():
    print(f"   {cls}: {cnt} εικόνες")
print(f"   ΣΥΝΟΛΟ: {sum(train_counts.values())}")

print("\n📋 TEST SET:")
for cls, cnt in test_counts.items():
    print(f"   {cls}: {cnt} εικόνες")
print(f"   ΣΥΝΟΛΟ: {sum(test_counts.values())}")

CLASS_NAMES = list(train_counts.keys())

# Γράφημα κατανομής
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
colors = ['#27ae60', '#e74c3c']

bars1 = axes[0].bar(train_counts.keys(), train_counts.values(), color=colors)
axes[0].set_title('Κατανομή - Training Set', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Αριθμός Εικόνων')
for bar, cnt in zip(bars1, train_counts.values()):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, str(cnt), ha='center', fontweight='bold', fontsize=14)

bars2 = axes[1].bar(test_counts.keys(), test_counts.values(), color=colors)
axes[1].set_title('Κατανομή - Test Set', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Αριθμός Εικόνων')
for bar, cnt in zip(bars2, test_counts.values()):
    axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, str(cnt), ha='center', fontweight='bold', fontsize=14)

plt.tight_layout()
plt.savefig('01_class_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

# Pie charts
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].pie(train_counts.values(), labels=train_counts.keys(), autopct='%1.1f%%', colors=colors, explode=[0.05,0.05])
axes[0].set_title('Training Set - Ποσοστά', fontweight='bold')
axes[1].pie(test_counts.values(), labels=test_counts.keys(), autopct='%1.1f%%', colors=colors, explode=[0.05,0.05])
axes[1].set_title('Test Set - Ποσοστά', fontweight='bold')
plt.tight_layout()
plt.savefig('02_class_pie_charts.png', dpi=150, bbox_inches='tight')
plt.show()

# Δείγματα εικόνων
fig, axes = plt.subplots(2, 5, figsize=(18, 8))
for i, cls in enumerate(CLASS_NAMES):
    cls_path = os.path.join(TRAIN_DIR, cls)
    imgs = os.listdir(cls_path)[:5]
    for j, img_name in enumerate(imgs):
        img = Image.open(os.path.join(cls_path, img_name))
        axes[i, j].imshow(img, cmap='gray')
        axes[i, j].axis('off')
        if j == 0:
            axes[i, j].set_ylabel(cls, fontsize=14, fontweight='bold')
plt.suptitle('Δείγματα Ακτινογραφιών ανά Κατηγορία', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('03_sample_images.png', dpi=150, bbox_inches='tight')
plt.show()

# Ανάλυση Pixel Intensity
def get_mean_intensities(directory, class_name, n=30):
    intensities = []
    cls_path = os.path.join(directory, class_name)
    for img_name in os.listdir(cls_path)[:n]:
        try:
            img = Image.open(os.path.join(cls_path, img_name)).convert('L')
            intensities.append(np.mean(np.array(img)))
        except:
            pass
    return intensities

normal_intensities = get_mean_intensities(TRAIN_DIR, 'NORMAL')
pneumonia_intensities = get_mean_intensities(TRAIN_DIR, 'PNEUMONIA')

print(f"\n📊 PIXEL INTENSITY ANALYSIS:")
print(f"   NORMAL - Mean: {np.mean(normal_intensities):.2f} ± {np.std(normal_intensities):.2f}")
print(f"   PNEUMONIA - Mean: {np.mean(pneumonia_intensities):.2f} ± {np.std(pneumonia_intensities):.2f}")

fig, ax = plt.subplots(figsize=(10, 5))
ax.boxplot([normal_intensities, pneumonia_intensities], labels=['NORMAL', 'PNEUMONIA'])
ax.set_title('Σύγκριση Mean Pixel Intensity', fontweight='bold', fontsize=14)
ax.set_ylabel('Mean Intensity (0-255)')
ax.grid(True, alpha=0.3)
plt.savefig('04_pixel_intensity.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# 3. ΠΡΟΕΤΟΙΜΑΣΙΑ ΔΕΔΟΜΕΝΩΝ
# ============================================================

print("\n" + "="*70)
print("🔄 3. ΠΡΟΕΤΟΙΜΑΣΙΑ ΔΕΔΟΜΕΝΩΝ")
print("="*70)

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)

test_datagen = ImageDataGenerator(rescale=1./255)

print("\n📂 Δημιουργία Generators...")
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='binary', subset='training', shuffle=True, seed=SEED
)

val_generator = train_datagen.flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='binary', subset='validation', shuffle=False, seed=SEED
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='binary', shuffle=False
)

print(f"\n✅ Training samples: {train_generator.samples}")
print(f"✅ Validation samples: {val_generator.samples}")
print(f"✅ Test samples: {test_generator.samples}")

CLASS_NAMES = list(train_generator.class_indices.keys())


# ============================================================
# 4. ΕΚΠΑΙΔΕΥΣΗ ΜΟΝΤΕΛΩΝ
# ============================================================

print("\n" + "="*70)
print("🏗️ 4. ΕΚΠΑΙΔΕΥΣΗ ΜΟΝΤΕΛΩΝ")
print("="*70)

callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
]

all_results = {}
all_histories = {}


# --- ΜΟΝΤΕΛΟ 1: Custom CNN ---
print("\n" + "-"*50)
print("🔹 ΜΟΝΤΕΛΟ 1: Custom CNN")
print("-"*50)

cnn_model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=INPUT_SHAPE),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),
    
    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),
    
    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),
    
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
], name='Custom_CNN')

cnn_model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss='binary_crossentropy', metrics=['accuracy'])

cnn_params = cnn_model.count_params()
print(f"Παράμετροι: {cnn_params:,}")

history_cnn = cnn_model.fit(train_generator, epochs=EPOCHS, validation_data=val_generator,
                            callbacks=callbacks, verbose=1)
all_histories['Custom CNN'] = history_cnn


# --- ΜΟΝΤΕΛΟ 2: VGG16 Transfer Learning ---
print("\n" + "-"*50)
print("🔹 ΜΟΝΤΕΛΟ 2: VGG16 Transfer Learning")
print("-"*50)

train_generator.reset()
val_generator.reset()

base_vgg = VGG16(weights='imagenet', include_top=False, input_shape=INPUT_SHAPE)
base_vgg.trainable = False

vgg_model = models.Sequential([
    base_vgg,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
], name='VGG16_Transfer')

vgg_model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss='binary_crossentropy', metrics=['accuracy'])

vgg_trainable = sum([np.prod(v.shape) for v in vgg_model.trainable_weights])
vgg_frozen = sum([np.prod(v.shape) for v in vgg_model.non_trainable_weights])
print(f"Trainable: {vgg_trainable:,} | Frozen: {vgg_frozen:,}")

history_vgg = vgg_model.fit(train_generator, epochs=EPOCHS, validation_data=val_generator,
                            callbacks=callbacks, verbose=1)
all_histories['VGG16'] = history_vgg


# --- ΜΟΝΤΕΛΟ 3: MobileNetV2 Transfer Learning ---
print("\n" + "-"*50)
print("🔹 ΜΟΝΤΕΛΟ 3: MobileNetV2 Transfer Learning")
print("-"*50)

train_generator.reset()
val_generator.reset()

base_mobile = MobileNetV2(weights='imagenet', include_top=False, input_shape=INPUT_SHAPE)
base_mobile.trainable = False

mobile_model = models.Sequential([
    base_mobile,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
], name='MobileNetV2_Transfer')

mobile_model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                     loss='binary_crossentropy', metrics=['accuracy'])

mobile_trainable = sum([np.prod(v.shape) for v in mobile_model.trainable_weights])
print(f"Trainable: {mobile_trainable:,}")

history_mobile = mobile_model.fit(train_generator, epochs=EPOCHS, validation_data=val_generator,
                                  callbacks=callbacks, verbose=1)
all_histories['MobileNetV2'] = history_mobile


# ============================================================
# 5. ΑΞΙΟΛΟΓΗΣΗ ΜΟΝΤΕΛΩΝ
# ============================================================

print("\n" + "="*70)
print("📊 5. ΑΞΙΟΛΟΓΗΣΗ ΜΟΝΤΕΛΩΝ")
print("="*70)

models_dict = {
    'Custom CNN': cnn_model,
    'VGG16': vgg_model,
    'MobileNetV2': mobile_model
}

def evaluate_model(model, generator, name):
    generator.reset()
    preds = model.predict(generator, verbose=0)
    y_pred = (preds > 0.5).astype(int).flatten()
    y_true = generator.classes
    y_proba = preds.flatten()
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    cm = confusion_matrix(y_true, y_pred)
    
    # Υπολογισμός TP, TN, FP, FN
    tn, fp, fn, tp = cm.ravel()
    
    return {
        'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1,
        'roc_auc': roc_auc, 'confusion_matrix': cm,
        'y_true': y_true, 'y_pred': y_pred, 'y_proba': y_proba,
        'fpr': fpr, 'tpr': tpr,
        'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn
    }

for name, model in models_dict.items():
    print(f"\n📊 {name}:")
    all_results[name] = evaluate_model(model, test_generator, name)
    r = all_results[name]
    print(f"   Accuracy:  {r['accuracy']:.4f}")
    print(f"   Precision: {r['precision']:.4f}")
    print(f"   Recall:    {r['recall']:.4f}")
    print(f"   F1-Score:  {r['f1']:.4f}")
    print(f"   ROC-AUC:   {r['roc_auc']:.4f}")


# ============================================================
# 6. ΓΡΑΦΗΜΑΤΑ
# ============================================================

print("\n" + "="*70)
print("📈 6. ΔΗΜΙΟΥΡΓΙΑ ΓΡΑΦΗΜΑΤΩΝ")
print("="*70)

# Training History
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for i, (name, history) in enumerate(all_histories.items()):
    axes[0, i].plot(history.history['accuracy'], 'b-', label='Train', linewidth=2)
    axes[0, i].plot(history.history['val_accuracy'], 'r-', label='Validation', linewidth=2)
    axes[0, i].set_title(f'{name} - Accuracy', fontweight='bold')
    axes[0, i].set_xlabel('Epoch')
    axes[0, i].legend()
    axes[0, i].grid(True, alpha=0.3)
    
    axes[1, i].plot(history.history['loss'], 'b-', label='Train', linewidth=2)
    axes[1, i].plot(history.history['val_loss'], 'r-', label='Validation', linewidth=2)
    axes[1, i].set_title(f'{name} - Loss', fontweight='bold')
    axes[1, i].set_xlabel('Epoch')
    axes[1, i].legend()
    axes[1, i].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('05_training_history.png', dpi=150, bbox_inches='tight')
plt.show()

# Confusion Matrices
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, (name, results) in enumerate(all_results.items()):
    sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[i],
                annot_kws={'size': 20, 'fontweight': 'bold'})
    axes[i].set_title(f'{name}', fontweight='bold', fontsize=14)
    axes[i].set_xlabel('Predicted')
    axes[i].set_ylabel('True')
plt.suptitle('Confusion Matrices', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('06_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()

# ROC Curves
plt.figure(figsize=(10, 8))
colors = ['#3498db', '#e74c3c', '#2ecc71']
for i, (name, results) in enumerate(all_results.items()):
    plt.plot(results['fpr'], results['tpr'], color=colors[i], linewidth=2,
             label=f"{name} (AUC = {results['roc_auc']:.4f})")
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC = 0.5)')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - Σύγκριση Μοντέλων', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('07_roc_curves.png', dpi=150, bbox_inches='tight')
plt.show()

# Model Comparison Bar Chart
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
model_names = list(all_results.keys())

data = {}
for name in model_names:
    data[name] = [all_results[name]['accuracy'], all_results[name]['precision'],
                  all_results[name]['recall'], all_results[name]['f1'],
                  all_results[name]['roc_auc']]

x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(14, 7))
bars1 = ax.bar(x - width, data['Custom CNN'], width, label='Custom CNN', color='#3498db')
bars2 = ax.bar(x, data['VGG16'], width, label='VGG16', color='#e74c3c')
bars3 = ax.bar(x + width, data['MobileNetV2'], width, label='MobileNetV2', color='#2ecc71')

ax.set_ylabel('Score', fontsize=12)
ax.set_title('Σύγκριση Μοντέλων - Όλες οι Μετρικές', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11)
ax.legend(fontsize=11)
ax.set_ylim(0, 1.15)
ax.grid(axis='y', alpha=0.3)

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.02, f'{h:.3f}',
                ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('08_model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# 7. ΣΥΓΚΕΝΤΡΩΤΙΚΗ ΑΝΑΦΟΡΑ - ΑΠΟΤΕΛΕΣΜΑΤΑ & ΣΥΜΠΕΡΑΣΜΑΤΑ
# ============================================================

print("\n" + "="*70)
print("📋 7. ΣΥΓΚΕΝΤΡΩΤΙΚΗ ΑΝΑΦΟΡΑ ΑΠΟΤΕΛΕΣΜΑΤΩΝ")
print("="*70)

# Εύρεση καλύτερου μοντέλου
best_acc_model = max(all_results, key=lambda x: all_results[x]['accuracy'])
best_recall_model = max(all_results, key=lambda x: all_results[x]['recall'])
best_f1_model = max(all_results, key=lambda x: all_results[x]['f1'])
best_auc_model = max(all_results, key=lambda x: all_results[x]['roc_auc'])

report = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    ΣΥΓΚΕΝΤΡΩΤΙΚΗ ΑΝΑΦΟΡΑ ΑΠΟΤΕΛΕΣΜΑΤΩΝ                        ║
║                    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}                                    ║
╚══════════════════════════════════════════════════════════════════════════════╝

================================================================================
                              1. ΠΕΡΙΓΡΑΦΗ DATASET
================================================================================

📁 TRAINING SET:
   • NORMAL:    {train_counts.get('NORMAL', 0)} εικόνες
   • PNEUMONIA: {train_counts.get('PNEUMONIA', 0)} εικόνες
   • ΣΥΝΟΛΟ:    {sum(train_counts.values())} εικόνες

📁 TEST SET:
   • NORMAL:    {test_counts.get('NORMAL', 0)} εικόνες
   • PNEUMONIA: {test_counts.get('PNEUMONIA', 0)} εικόνες
   • ΣΥΝΟΛΟ:    {sum(test_counts.values())} εικόνες

📊 PIXEL INTENSITY:
   • NORMAL Mean:    {np.mean(normal_intensities):.2f} ± {np.std(normal_intensities):.2f}
   • PNEUMONIA Mean: {np.mean(pneumonia_intensities):.2f} ± {np.std(pneumonia_intensities):.2f}

================================================================================
                           2. ΠΑΡΑΜΕΤΡΟΙ ΕΚΠΑΙΔΕΥΣΗΣ
================================================================================

   • Image Size:     {IMG_SIZE}
   • Batch Size:     {BATCH_SIZE}
   • Epochs:         {EPOCHS}
   • Learning Rate:  {LEARNING_RATE}
   • Optimizer:      Adam
   • Loss Function:  Binary Crossentropy

   DATA AUGMENTATION:
   • Rotation:       ±20°
   • Width Shift:    ±20%
   • Height Shift:   ±20%
   • Shear:          ±20%
   • Zoom:           ±20%
   • Horizontal Flip: Yes

================================================================================
                         3. ΑΠΟΤΕΛΕΣΜΑΤΑ ΑΝΑ ΜΟΝΤΕΛΟ
================================================================================

┌─────────────────────────────────────────────────────────────────────────────┐
│                            CUSTOM CNN                                        │
├─────────────────────────────────────────────────────────────────────────────┤
│  Accuracy:    {all_results['Custom CNN']['accuracy']:.4f}  ({all_results['Custom CNN']['accuracy']*100:.2f}%)                                     │
│  Precision:   {all_results['Custom CNN']['precision']:.4f}  ({all_results['Custom CNN']['precision']*100:.2f}%)                                     │
│  Recall:      {all_results['Custom CNN']['recall']:.4f}  ({all_results['Custom CNN']['recall']*100:.2f}%)                                     │
│  F1-Score:    {all_results['Custom CNN']['f1']:.4f}                                                  │
│  ROC-AUC:     {all_results['Custom CNN']['roc_auc']:.4f}                                                  │
│                                                                             │
│  Confusion Matrix:                                                          │
│  ┌──────────────┬───────────────┬───────────────────┐                       │
│  │              │ Pred NORMAL   │ Pred PNEUMONIA    │                       │
│  ├──────────────┼───────────────┼───────────────────┤                       │
│  │ True NORMAL  │ TN = {all_results['Custom CNN']['TN']:>3}      │ FP = {all_results['Custom CNN']['FP']:>3}            │                       │
│  │ True PNEUM.  │ FN = {all_results['Custom CNN']['FN']:>3}      │ TP = {all_results['Custom CNN']['TP']:>3}            │                       │
│  └──────────────┴───────────────┴───────────────────┘                       │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                          VGG16 TRANSFER LEARNING                             │
├─────────────────────────────────────────────────────────────────────────────┤
│  Accuracy:    {all_results['VGG16']['accuracy']:.4f}  ({all_results['VGG16']['accuracy']*100:.2f}%)                                     │
│  Precision:   {all_results['VGG16']['precision']:.4f}  ({all_results['VGG16']['precision']*100:.2f}%)                                     │
│  Recall:      {all_results['VGG16']['recall']:.4f}  ({all_results['VGG16']['recall']*100:.2f}%)                                     │
│  F1-Score:    {all_results['VGG16']['f1']:.4f}                                                  │
│  ROC-AUC:     {all_results['VGG16']['roc_auc']:.4f}                                                  │
│                                                                             │
│  Confusion Matrix:                                                          │
│  ┌──────────────┬───────────────┬───────────────────┐                       │
│  │              │ Pred NORMAL   │ Pred PNEUMONIA    │                       │
│  ├──────────────┼───────────────┼───────────────────┤                       │
│  │ True NORMAL  │ TN = {all_results['VGG16']['TN']:>3}      │ FP = {all_results['VGG16']['FP']:>3}            │                       │
│  │ True PNEUM.  │ FN = {all_results['VGG16']['FN']:>3}      │ TP = {all_results['VGG16']['TP']:>3}            │                       │
│  └──────────────┴───────────────┴───────────────────┘                       │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                       MobileNetV2 TRANSFER LEARNING                          │
├─────────────────────────────────────────────────────────────────────────────┤
│  Accuracy:    {all_results['MobileNetV2']['accuracy']:.4f}  ({all_results['MobileNetV2']['accuracy']*100:.2f}%)                                     │
│  Precision:   {all_results['MobileNetV2']['precision']:.4f}  ({all_results['MobileNetV2']['precision']*100:.2f}%)                                     │
│  Recall:      {all_results['MobileNetV2']['recall']:.4f}  ({all_results['MobileNetV2']['recall']*100:.2f}%)                                     │
│  F1-Score:    {all_results['MobileNetV2']['f1']:.4f}                                                  │
│  ROC-AUC:     {all_results['MobileNetV2']['roc_auc']:.4f}                                                  │
│                                                                             │
│  Confusion Matrix:                                                          │
│  ┌──────────────┬───────────────┬───────────────────┐                       │
│  │              │ Pred NORMAL   │ Pred PNEUMONIA    │                       │
│  ├──────────────┼───────────────┼───────────────────┤                       │
│  │ True NORMAL  │ TN = {all_results['MobileNetV2']['TN']:>3}      │ FP = {all_results['MobileNetV2']['FP']:>3}            │                       │
│  │ True PNEUM.  │ FN = {all_results['MobileNetV2']['FN']:>3}      │ TP = {all_results['MobileNetV2']['TP']:>3}            │                       │
│  └──────────────┴───────────────┴───────────────────┘                       │
└─────────────────────────────────────────────────────────────────────────────┘

================================================================================
                          4. ΣΥΓΚΡΙΤΙΚΟΣ ΠΙΝΑΚΑΣ
================================================================================

┌───────────────┬──────────┬───────────┬──────────┬──────────┬─────────┐
│ Μοντέλο       │ Accuracy │ Precision │ Recall   │ F1-Score │ ROC-AUC │
├───────────────┼──────────┼───────────┼──────────┼──────────┼─────────┤
│ Custom CNN    │  {all_results['Custom CNN']['accuracy']:.4f}  │   {all_results['Custom CNN']['precision']:.4f}  │  {all_results['Custom CNN']['recall']:.4f}  │  {all_results['Custom CNN']['f1']:.4f}  │ {all_results['Custom CNN']['roc_auc']:.4f}  │
│ VGG16         │  {all_results['VGG16']['accuracy']:.4f}  │   {all_results['VGG16']['precision']:.4f}  │  {all_results['VGG16']['recall']:.4f}  │  {all_results['VGG16']['f1']:.4f}  │ {all_results['VGG16']['roc_auc']:.4f}  │
│ MobileNetV2   │  {all_results['MobileNetV2']['accuracy']:.4f}  │   {all_results['MobileNetV2']['precision']:.4f}  │  {all_results['MobileNetV2']['recall']:.4f}  │  {all_results['MobileNetV2']['f1']:.4f}  │ {all_results['MobileNetV2']['roc_auc']:.4f}  │
└───────────────┴──────────┴───────────┴──────────┴──────────┴─────────┘

🏆 ΚΑΛΥΤΕΡΟ ΜΟΝΤΕΛΟ ΑΝΑ ΜΕΤΡΙΚΗ:
   • Accuracy:  {best_acc_model} ({all_results[best_acc_model]['accuracy']:.4f})
   • Recall:    {best_recall_model} ({all_results[best_recall_model]['recall']:.4f})
   • F1-Score:  {best_f1_model} ({all_results[best_f1_model]['f1']:.4f})
   • ROC-AUC:   {best_auc_model} ({all_results[best_auc_model]['roc_auc']:.4f})

================================================================================
                           5. ΕΡΜΗΝΕΙΑ ΜΕΤΡΙΚΩΝ
================================================================================

📌 ACCURACY (Ακρίβεια):
   Ποσοστό σωστών προβλέψεων συνολικά.
   Καλύτερο: {best_acc_model} με {all_results[best_acc_model]['accuracy']*100:.2f}%

📌 PRECISION (Ακρίβεια Θετικών):
   Από όσους προβλέφθηκαν ως PNEUMONIA, πόσοι όντως είχαν.
   Υψηλό Precision = Λίγα False Positives (λάθος συναγερμοί)

📌 RECALL (Ευαισθησία) - ΚΡΙΣΙΜΟ ΓΙΑ ΙΑΤΡΙΚΗ!
   Πόσους πραγματικούς ασθενείς εντοπίζει το μοντέλο.
   Καλύτερο: {best_recall_model} με {all_results[best_recall_model]['recall']*100:.2f}%
   ⚠️ Χαμηλό Recall = Χαμένες διαγνώσεις (επικίνδυνο!)

📌 F1-SCORE:
   Αρμονικός μέσος Precision και Recall.
   Καλύτερο για συνολική σύγκριση μοντέλων.
   Καλύτερο: {best_f1_model} με {all_results[best_f1_model]['f1']:.4f}

📌 ROC-AUC:
   Ικανότητα διαχωρισμού μεταξύ κλάσεων.
   >0.9: Εξαιρετικό | 0.8-0.9: Καλό | 0.7-0.8: Μέτριο | <0.7: Αδύναμο
   Καλύτερο: {best_auc_model} με {all_results[best_auc_model]['roc_auc']:.4f}

================================================================================
                            6. ΣΥΜΠΕΡΑΣΜΑΤΑ
================================================================================

🎯 ΚΥΡΙΟ ΣΥΜΠΕΡΑΣΜΑ:
   Το μοντέλο {best_f1_model} επέτυχε την καλύτερη συνολική απόδοση
   με F1-Score {all_results[best_f1_model]['f1']:.4f}.

📊 TRANSFER LEARNING:
   {'Τα προ-εκπαιδευμένα μοντέλα (VGG16/MobileNetV2) υπερτερούν του Custom CNN.' if all_results['VGG16']['f1'] > all_results['Custom CNN']['f1'] or all_results['MobileNetV2']['f1'] > all_results['Custom CNN']['f1'] else 'Το Custom CNN είχε ανταγωνιστική απόδοση με τα προ-εκπαιδευμένα μοντέλα.'}
   Αυτό επιβεβαιώνει την αξία της μεταφοράς γνώσης από το ImageNet.

⚕️ ΚΛΙΝΙΚΗ ΣΗΜΑΣΙΑ:
   • Το Recall είναι ΚΡΙΣΙΜΟ σε ιατρικές εφαρμογές
   • Recall {all_results[best_recall_model]['recall']*100:.1f}% = Εντοπίζονται {int(all_results[best_recall_model]['recall'] * test_counts.get('PNEUMONIA', 20))}/{test_counts.get('PNEUMONIA', 20)} ασθενείς
   • False Negatives (χαμένες διαγνώσεις): {all_results[best_recall_model]['FN']}

⚠️ ΠΕΡΙΟΡΙΣΜΟΙ:
   • Μικρό dataset ({sum(train_counts.values())} training, {sum(test_counts.values())} test)
   • Απαιτείται επικύρωση σε μεγαλύτερα datasets
   • Χρειάζεται κλινική δοκιμή πριν την πραγματική χρήση

================================================================================
                         7. ΑΡΧΕΙΑ ΠΟΥ ΔΗΜΙΟΥΡΓΗΘΗΚΑΝ
================================================================================

   📊 ΓΡΑΦΗΜΑΤΑ:
   • 01_class_distribution.png    - Κατανομή κλάσεων (bar chart)
   • 02_class_pie_charts.png      - Κατανομή κλάσεων (pie charts)
   • 03_sample_images.png         - Δείγματα ακτινογραφιών
   • 04_pixel_intensity.png       - Ανάλυση pixel intensity
   • 05_training_history.png      - Training/Validation curves
   • 06_confusion_matrices.png    - Confusion matrices
   • 07_roc_curves.png            - ROC curves
   • 08_model_comparison.png      - Σύγκριση μετρικών

   📄 ΑΡΧΕΙΑ ΔΕΔΟΜΕΝΩΝ:
   • results_summary.txt          - Αυτή η αναφορά
   • results_comparison.csv       - Πίνακας αποτελεσμάτων

   🤖 ΜΟΝΤΕΛΑ:
   • model_custom_cnn.h5
   • model_vgg16.h5
   • model_mobilenetv2.h5

================================================================================
"""

# Εκτύπωση αναφοράς
print(report)

# Αποθήκευση σε αρχείο
with open('results_summary.txt', 'w', encoding='utf-8') as f:
    f.write(report)
print("\n✅ Αποθηκεύτηκε: results_summary.txt")

# Αποθήκευση CSV
comparison_df = pd.DataFrame({
    'Μοντέλο': list(all_results.keys()),
    'Accuracy': [all_results[m]['accuracy'] for m in all_results],
    'Precision': [all_results[m]['precision'] for m in all_results],
    'Recall': [all_results[m]['recall'] for m in all_results],
    'F1-Score': [all_results[m]['f1'] for m in all_results],
    'ROC-AUC': [all_results[m]['roc_auc'] for m in all_results],
    'TP': [all_results[m]['TP'] for m in all_results],
    'TN': [all_results[m]['TN'] for m in all_results],
    'FP': [all_results[m]['FP'] for m in all_results],
    'FN': [all_results[m]['FN'] for m in all_results],
})
comparison_df.to_csv('results_comparison.csv', index=False, encoding='utf-8-sig')
print("✅ Αποθηκεύτηκε: results_comparison.csv")

# Αποθήκευση μοντέλων
print("\n💾 Αποθήκευση μοντέλων...")
cnn_model.save('model_custom_cnn.h5')
vgg_model.save('model_vgg16.h5')
mobile_model.save('model_mobilenetv2.h5')
print("✅ Μοντέλα αποθηκεύτηκαν!")

print("\n" + "="*70)
print("✅ ΟΛΟΚΛΗΡΩΣΗ ΑΝΑΛΥΣΗΣ!")
print("="*70)

input("\n\nΠάτα Enter για έξοδο...")