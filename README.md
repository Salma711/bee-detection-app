# 🐝 Bee Detection App

A computer vision application designed to detect bees in images using a custom-trained **YOLO11** object detection model. Built with **Streamlit**, the app provides an interactive web interface that allows users to upload images and visualize detection results in real time.

## 📌 Overview

This project demonstrates the application of deep learning and object detection techniques to bee detection. The model analyzes uploaded images, identifies bees, and highlights detected objects using bounding boxes.

The application combines the detection capabilities of YOLO11 with Streamlit's simple and interactive interface, making the model accessible without requiring users to interact directly with the underlying code.

## ✨ Features

- Upload images for bee detection.
- Detect bees using a custom-trained YOLO11 model.
- Visualize detected bees with bounding boxes.
- Display model predictions through an interactive interface.
- Simple and user-friendly web application.

## 🛠️ Technologies Used

- **Python** — Core programming language.
- **YOLO11 (Ultralytics)** — Object detection model.
- **Streamlit** — Web application framework.
- **OpenCV** — Image processing and visualization.
- **Pillow** — Image handling.

## 🚀 Getting Started

### Prerequisites

Make sure you have Python installed on your system.

### Installation

1. Clone the repository:

   ```bash
   git clone <repository-url>
   cd <repository-name>
   ```

2. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Make sure your trained YOLO11 model weights are available in the project directory.

### Run the Application

Start the Streamlit application using:

```bash
streamlit run app.py
```

The application will open in your browser, allowing you to upload images and run bee detection.

## 📂 Project Structure

```text
Bee-Detection/
│
├── app.py              # Streamlit application
├── best.pt             # Trained YOLO11 model weights
├── requirements.txt     # Project dependencies
└── README.md            # Project documentation
```

*Note: Update the file structure according to your actual project.*

## 🧠 Model

The application uses a custom-trained YOLO11 object detection model. The model was trained to identify bees in images and generate predictions based on learned visual features.

The trained weights are loaded into the application to perform inference on uploaded images.

## 🎯 Project Objective

The main objective of this project is to explore the use of deep learning and computer vision for automated bee detection, while providing an accessible interface for testing and visualizing model predictions.

## 👩‍💻 Author

Developed as a computer vision and deep learning project.
