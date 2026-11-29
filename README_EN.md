# Coin and Banknote Detection Using Image Processing

**Academic project — Python, OpenCV and NumPy**

This project explores the detection of coins and banknotes in Algerian dinars (DZD) from images using classical image-processing and computer-vision techniques.

> **Note:** this is an academic prototype based on geometric rules and fixed pixel thresholds. It is not a trained AI model. Returned denominations are experimental estimates and are not guaranteed to be reliable under all imaging conditions.

## Features

- Grayscale conversion and Gaussian low-pass filtering.
- Automatic Otsu thresholding and morphological opening.
- Contour extraction and candidate-object detection.
- Geometry-based classification of objects as coins or banknotes.
- Experimental DZD value estimation from contour area and bounding-box width.
- Grouping of detections with overlapping bounding rectangles.
- Annotated display and click interaction to highlight a detected object.

## Requirements

- Python 3
- OpenCV
- NumPy

Install dependencies:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
python main.py --image data/mmoney.jpeg
python main.py --image data/money.jpg --save outputs/money_result.png
python main.py --image data/money.jpg --save outputs/money_result.png --no-display
```

The default input is `data/money.jpg`. Click an object in the OpenCV window to highlight it and print its estimated value and overlap-group information in the terminal.

## Processing pipeline

1. Convert the input image to grayscale and apply Gaussian smoothing.
2. Segment the foreground using Otsu thresholding.
3. Clean the binary mask with a morphological opening.
4. Extract external contours and discard small candidates.
5. Use aspect ratio and circularity to classify each candidate as a coin or banknote.
6. Apply fixed pixel thresholds to estimate a DZD denomination.
7. Detect connected groups of overlapping bounding boxes.

## Limitations

The pixel thresholds are sensitive to image scale, camera distance, lighting, shadows, background and object overlap. The prototype uses shape and size heuristics rather than learning denomination features from a dataset. A future version could use a labelled dataset, scale calibration and quantitative evaluation on varied images.

See [`README.md`](README.md) for the French documentation.
