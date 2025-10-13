# Amazon ML Challenge - Entity Value Extraction

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-active-success.svg)

A comprehensive machine learning solution for the **Amazon ML Challenge** that extracts structured entity values (weight, dimensions, volume, voltage, wattage, etc.) from product images using advanced OCR and deep learning techniques. This project automates structured data extraction for large-scale e-commerce environments, focusing on product attribute recognition from images.

---

##  Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Problem Statement](#-problem-statement)
- [Dataset Description](#-dataset-description)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage Guide](#-usage-guide)
- [Pipeline Architecture](#-pipeline-architecture)
- [Output Format](#-output-format)
- [Evaluation Metrics](#-evaluation-metrics)
- [Technologies Used](#-technologies-used)
- [Results](#-results)
- [Contributing](#-contributing)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)

---

## 🎯 Overview

This repository provides an end-to-end framework for automated entity extraction from product images, targeting the extraction of attribute-value pairs for integration into e-commerce catalogs. The solution leverages state-of-the-art Optical Character Recognition (OCR), intelligent preprocessing pipelines, and deep learning models for accurate attribute recognition and value extraction.

### Why This Matters

In large-scale e-commerce platforms, product information is often incomplete or inconsistent. Manual extraction of attributes from product images is time-consuming and error-prone. This automated solution:

- **Improves Data Quality**: Ensures consistent and accurate product attributes
- **Scales Efficiently**: Handles thousands of products automatically
- **Reduces Manual Effort**: Minimizes human intervention in data extraction
- **Enhances User Experience**: Provides complete product information to customers

---

## ✨ Key Features
-  **Intelligent Image Preprocessing**: Enhances image quality for better text recognition
-  **Entity Recognition**: Identifies and extracts specific product attributes (weight, dimensions, voltage, etc.)
-  **Unit Normalization**: Converts extracted values to standardized units
-  **Batch Processing**: Handles large datasets efficiently
-  **Performance Metrics**: Comprehensive evaluation using F1 score
-  **Modular Architecture**: Easy to extend and customize

---

## 💡 Problem Statement

The challenge involves extracting specific entity values from product images. Given a product image and an entity name (e.g., "item_weight", "width", "voltage"), the model must:

1. Analyze the product image
2. Identify relevant text and visual information
3. Extract the specific entity value
4. Return the value with the appropriate unit

### Supported Entity Types

- **Physical Dimensions**: item_weight, width, height, depth, item_volume
- **Electrical Properties**: voltage, wattage
- **Capacity**: maximum_weight_recommendation
- And more...

---

## 📊 Dataset Description

The dataset consists of product images with associated metadata:

### Training Data Structure

| Column | Description | Example |
|--------|-------------|---------|
| `index` | Unique identifier for each record | 1, 2, 3... |
| `image_link` | URL to the product image | https://example.com/image.jpg |
| `group_id` | Product category identifier | Electronics, Home & Kitchen |
| `entity_name` | Target attribute to extract | item_weight, voltage |
| `entity_value` | Ground truth value (training only) | 500 gram, 220 volt |

### Test Data Structure

Similar to training data but **without** the `entity_value` column.

### Dataset Location

```
dataset/
├── train.csv          # Training data with labels
├── test.csv           # Test data for predictions
└── sample_test.csv    # Sample test file for validation
```

---

##  Project Structure

```
amazon-ml/
│
├── output/
│   ├── main.py                          # Entry point for batch prediction
│   ├── main_model.py                    # Full training and evaluation pipeline
│   ├── Processor.py                     # Core OCR and image processing logic
│   └── main_processor_explanation.md    # Detailed pipeline explanation
│
├── dataset/
│   ├── train.csv                        # Labeled training data
│   ├── test.csv                         # Test data without labels
│   ├── sample_test.csv                  # Sample test cases
│   └── predictions.csv                  # Generated predictions
│
├── models/                              # Saved model files (optional)
│   └── trained_models/
│
├── notebooks/                           # Jupyter notebooks for exploration
│   └── data_exploration.ipynb
│
├── utils/                               # Helper functions and utilities
│   ├── image_utils.py
│   └── text_processing.py
│
├── requirements.txt                     # Python dependencies
├── README.md                            # Project documentation
├── LICENSE                              # MIT License
└── .gitignore                           # Git ignore file
```

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Internet connection (for downloading images)

### Step 1: Clone the Repository

```bash
git clone https://github.com/Omesh2004/amazon-ml.git
cd amazon-ml
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Dataset Setup

1. Place your dataset files in the `dataset/` directory:
   - `train.csv`
   - `test.csv`
   - `sample_test.csv` (optional)

2. Ensure image URLs in the CSV files are accessible

---

## 📖 Usage Guide

### Quick Start

For a quick test run with sample data:

```bash
python output/main.py
```

### Batch Prediction

To run predictions on the entire test dataset:

```bash
python output/main.py --input dataset/test.csv --output predictions.csv
```

### Training and Evaluation

To train the model and evaluate performance:

```bash
python output/main_model.py --mode train --data dataset/train.csv
```

### Evaluation Only

To evaluate an existing model:

```bash
python output/main_model.py --mode evaluate --model models/trained_models/best_model.pkl
```

### Command Line Arguments

The scripts support various command-line arguments for customization:

```bash
python output/main.py --help
```

**Common Arguments:**
- `--input`: Path to input CSV file
- `--output`: Path to output predictions file
- `--batch-size`: Number of images to process in parallel
- `--verbose`: Enable detailed logging
- `--model-path`: Path to pre-trained model

---

##  Pipeline Architecture

### High-Level Workflow

```
Input Image → Download → Preprocess → OCR → Text Extraction → 
Entity Recognition → Value Normalization → Output Prediction
```

### Detailed Components

#### 1. **Image Acquisition**
- Downloads product images from provided URLs
- Implements retry logic for failed downloads
- Handles various image formats (JPEG, PNG, WebP)

#### 2. **Image Preprocessing**
- Resizing and normalization
- Noise reduction
- Contrast enhancement
- Orientation correction

#### 3. **OCR Processing** (`Processor.py`)
- Applies OCR to extract text from images
- Uses multiple OCR engines for better accuracy
- Implements fallback mechanisms

#### 4. **Entity Recognition**
- Identifies relevant entity mentions in extracted text
- Uses pattern matching and NLP techniques
- Context-aware entity extraction

#### 5. **Value Normalization**
- Converts values to standard units
- Handles unit variations (kg/kilogram, cm/centimeter)
- Validates extracted values

#### 6. **Output Generation**
- Formats predictions according to competition requirements
- Handles missing or ambiguous entities

### Core Processing Logic

Refer to `main_processor_explanation.md` for an in-depth explanation of the processing pipeline in plain English.

---

## 📤 Output Format

Predictions are saved in CSV format with the following structure:

### Example Output (`test_out_YYYYMMDD_HHMMSS.csv`)

```csv
index,prediction
1,34 gram
2,12.5 inch
3,220 volt
4,
5,500 millilitre
```

### Important Notes

- **Empty Predictions**: Return an empty string if the entity is not found in the image
- **Unit Requirements**: Values must include the appropriate unit (gram, inch, volt, etc.)
- **Format**: `<numeric_value> <unit>` (e.g., "34 gram", "12.5 inch")
- **Allowed Units**: Must match the competition's unit specifications

### Unit Specifications by Entity

| Entity Name | Allowed Units |
|-------------|---------------|
| item_weight | gram, kilogram, microgram, milligram, ounce, pound, ton |
| width/height/depth | centimetre, foot, inch, metre, millimetre, yard |
| item_volume | centilitre, cubic foot, cubic inch, cup, decilitre, fluid ounce, gallon, imperial gallon, litre, microlitre, millilitre, pint, quart |
| voltage | kilovolt, millivolt, volt |
| wattage | kilowatt, watt |

---

## 📊 Evaluation Metrics

### Primary Metric: F1 Score

The competition uses the **F1 score** to evaluate model performance. The F1 score is the harmonic mean of precision and recall:

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

### Calculation Details

- **True Positive (TP)**: Correctly predicted entity value (exact match with ground truth)
- **False Positive (FP)**: Predicted value when ground truth is empty, or incorrect prediction
- **False Negative (FN)**: Empty prediction when ground truth has a value

### Additional Metrics

- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **Accuracy**: Percentage of exact matches

---

## 🛠️ Technologies Used

### Core Libraries

- **Python 3.8+**: Primary programming language
- **Pandas**: Data manipulation and CSV processing
- **NumPy**: Numerical computations
- **PIL/Pillow**: Image processing
- **OpenCV**: Computer vision operations
- **Requests**: HTTP requests for image downloading

### OCR Engines

- **Tesseract OCR**: Open-source OCR engine
- **EasyOCR**: Deep learning-based OCR
- **PaddleOCR**: Multi-language OCR support

### Machine Learning

- **scikit-learn**: Machine learning utilities
- **TensorFlow/PyTorch**: Deep learning frameworks (if applicable)
- **Transformers**: Pre-trained NLP models

### Additional Tools

- **Regex**: Pattern matching for entity extraction
- **Logging**: Comprehensive logging system
- **Concurrent Processing**: Multi-threading for batch operations

---

## 📈 Results

### Performance Metrics

| Metric | Training Set | Validation Set | Test Set |
|--------|-------------|----------------|----------|
| F1 Score | 0.XX | 0.XX | 0.XX |
| Precision | 0.XX | 0.XX | 0.XX |
| Recall | 0.XX | 0.XX | 0.XX |

*Note: Update these values with your actual results*

### Sample Predictions

Examples of successful predictions:

```
Image: Product with weight label → Prediction: "500 gram" ✓
Image: Voltage specification → Prediction: "220 volt" ✓
Image: Dimension label → Prediction: "15.5 inch" ✓
```

---

##  Contributing

Contributions are welcome! Here's how you can contribute:

### Reporting Bugs

1. Check if the bug has already been reported in [Issues](https://github.com/Omesh2004/amazon-ml/issues)
2. If not, create a new issue with:
   - Clear description of the bug
   - Steps to reproduce
   - Expected vs actual behavior
   - Screenshots (if applicable)

### Proposing Features

1. Open an issue to discuss the feature
2. Provide detailed explanation and use cases
3. Wait for feedback before implementing

### Submitting Pull Requests

1. Fork the repository
2. Create a new branch: `git checkout -b feature/your-feature-name`
3. Make your changes and commit: `git commit -m 'Add some feature'`
4. Push to the branch: `git push origin feature/your-feature-name`
5. Open a Pull Request with a clear description

### Code Style

- Follow PEP 8 guidelines
- Add docstrings to functions and classes
- Include unit tests for new features
- Update documentation as needed

---

##  License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

### MIT License Summary

-  Commercial use
-  Modification
-  Distribution
-  Private use
-  Liability and warranty limitations

---

##  Acknowledgments

- **Amazon ML Challenge** organizers for providing the dataset and problem statement
- **Open-source community** for the amazing libraries and tools
- **Contributors** who helped improve this project
- **Tesseract**, **EasyOCR**, and **PaddleOCR** teams for excellent OCR solutions

---

##  Contact & Support

- **Issues**: [GitHub Issues](https://github.com/Omesh2004/amazon-ml/issues)
- **Discussions**: [GitHub Discussions](https://github.com/Omesh2004/amazon-ml/discussions)
- **Documentation**: See `main_processor_explanation.md` for detailed pipeline explanation
- **email**:omeshmehta70@gmail.com
---



### Version 1.0.0 (Current)
- Initial release
- Core OCR pipeline implementation
- Batch prediction support
- F1 score evaluation

### Future Enhancements
- [ ] Ensemble model approach
- [ ] GPU acceleration support
- [ ] Real-time prediction API
- [ ] Web interface for easy testing
- [ ] Multi-language support

---

<div align="center">

 Star this repository if you found it helpful!
It was an interesting task to make this for amazon ml challenge 

</div>
