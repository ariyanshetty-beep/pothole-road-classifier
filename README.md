# Pothole vs Plain Road Classifier (CNN, Transfer Learning)

A convolutional neural network that classifies road images as **pothole** or **plain road**, built with TensorFlow/Keras using transfer learning from MobileNetV2. It reaches **96.8% accuracy on a held-out test set**, and I also tested it on **9 road photos I took myself in Mumbai**, where it got 7 right. Those photos show where it breaks.

![Training curves](images/training_curves.png)

## Why this problem

Potholes damage vehicles and cause accidents, and finding them still depends largely on manual reporting. An image classifier is the first building block of an automatic detection system, for example one running on dashcam footage.

## Dataset

- **Source:** [Pothole and Plain Road Images](https://www.kaggle.com/datasets/virenbr11/pothole-and-plain-rode-images) (Kaggle, virenbr11): about 740 road-surface images collected from the web
- **Classes:** `Plain`, `Pothole`

**Data cleaning was needed before training could even run:**
- About 26 files named `.jpg` were really WEBP, PNG or GIF images, which crash TensorFlow's decoder. Every image is re-saved as a clean RGB JPEG.
- 9 duplicate images (same picture, different file name) were removed using a 16×16 average hash, so no image appears in both train and test.
- The official test folder has only 16 images, so 15% of the training images per class are also held out. **Final split: 486 train / 121 validation / 124 test.**

The images are **not stored in this repository**. To run the notebook, download the dataset from Kaggle and extract it into `data/`, so that you have `data/My Dataset/train/...` and `data/My Dataset/test/...`.

## Approach

- **Backbone:** MobileNetV2 pretrained on ImageNet, convolutional base frozen
- **Augmentation:** random flip, rotation, zoom and contrast (active only during training)
- **Head:** GlobalAveragePooling → Dropout(0.2) → Dense(2, softmax): only 2,562 trainable parameters
- **Training:** Adam (1e-3), sparse categorical cross-entropy, EarlyStopping on validation loss (patience 3, best weights restored)
- **Fine-tuning:** unfreeze the last 20 MobileNetV2 layers and train at a learning rate of 1e-5

## Results

| Metric (test set, 124 images) | Value |
|---|---|
| Accuracy | **96.8%** |
| Precision (Pothole) | 95.2% |
| Recall (Pothole) | 98.4% |
| F1-score | 96.8% |
| Missed potholes / false alarms | 1 / 3 |

<img src="images/confusion_matrix.png" width="380" alt="Confusion matrix">

Fine-tuning the top 20 layers made **no measurable difference** (validation accuracy 95.9% before and after): the frozen ImageNet features were already enough for this dataset.

## Testing on my own road photos

The dataset is mostly daytime web images, so I photographed roads in Mumbai, mostly at night, and deliberately included hard cases: drain grates, a concrete crack, a sunken manhole, motion blur and glare. The photos are in [`sample_images/`](sample_images).

**7 of 9 correct (78%)**, compared with 97% on the dataset's test set:

| Photo | Actual | Predicted | P(pothole) | |
|---|---|---|---|---|
| Night street with a dog | Plain | Plain | 0.01 | ✅ |
| Night street with trees | Plain | Plain | 0.01 | ✅ |
| Parked cars, yellow line, drain grates | Plain | **Pothole** | 0.51 | ❌ |
| Divided road, bright LED glare | Plain | Plain | 0.02 | ✅ |
| Concrete with crack and drain cover | Plain | Plain | 0.11 | ✅ |
| Sunken manhole, motion blur | Pothole | Pothole | 0.88 | ✅ |
| Small dark patch in a wide lane | Pothole | **Plain** | 0.00 | ❌ |
| Broken wet road edge | Pothole | Pothole | 0.77 | ✅ |
| Tilted manhole under a flyover | Pothole | Pothole | 0.95 | ✅ |

![Predictions on my own photos](images/my_photos_predictions.png)

**What this shows:**
- Night lighting was *not* the main problem: both night-time plain roads were classified correctly with 99% confidence.
- Drain grates and road markings add the kind of dark, irregular texture the model links to potholes, producing a borderline false positive (0.51).
- The worst error is a **confident miss**: a small damaged patch in a wide street scene shrinks to a few pixels at 160×160, and the model calls it a plain road with near-100% confidence. A high test score does not guarantee real-world performance.

## How to run

```bash
git clone https://github.com/ariyanshetty-beep/pothole-road-classifier.git
cd pothole-road-classifier
pip install -r requirements.txt
# download the Kaggle dataset into data/ (see Dataset above), then:
jupyter notebook notebooks/pothole_classifier.ipynb
```

Runs on a CPU: training takes a few minutes.

## Project structure

```
pothole-road-classifier/
├── notebooks/
│   └── pothole_classifier.ipynb   # cleaning, training, evaluation, own-photo test
├── sample_images/                 # my 9 road photos (label in the file name)
├── images/                        # figures used in this README
├── data/                          # dataset goes here (not tracked by Git)
├── requirements.txt
└── README.md
```

## Limitations and next steps

- The dataset is small (about 730 images after cleaning) and mostly web imagery of non-Indian, daytime, asphalt roads.
- Classifying the whole image fails when the damage is a small part of the scene. Next steps: crop to the road area, or move to **object detection** (e.g. YOLO) to locate potholes inside the image.
- Add Indian-road and night-time images, with manholes, drain grates and speed breakers labelled correctly.

## Author

**Ariyan Shetty** · B.Sc. Data Science and Applied Statistics, NMIMS Mumbai

Built as part of the Deep Learning Lab coursework (Batch II).
