# 🐝 Bee Detection App

A web-based bee detection application built with **Streamlit** and powered by a custom-trained **YOLO11** object detection model. The app allows users to upload images and detect bees, displaying the results with bounding boxes around identified objects.

This project explores the application of deep learning and computer vision to insect detection through an interactive and user-friendly interface.

## 🚀 Live Demo

Try the application here: [Bee Detection App](https://bee-detection-app.streamlit.app/)

## Features

- Upload images for bee detection.
- Detect bees using a custom-trained YOLO11 model.
- Visualize detection results with bounding boxes.
- Interactive interface built with Streamlit.
- Sample image included for testing the model.

## Technologies Used

- **Python**
- **YOLO11** — Object detection
- **Streamlit** — Web application framework
- **Ultralytics** — YOLO model implementation
- **uv** — Python package and project management

## Project Structure

```text
Bee-Detection/
│
├── .gitignore
├── LICENSE
├── README.md
├── app.py
├── best.pt
├── pyproject.toml
├── sample_bees.jpg
└── uv.lock
```

## Getting Started

### Prerequisites

- Python
- [uv](https://docs.astral.sh/uv/) package manager

### Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/Salma711/bee-detection-app
   cd bee-detection-app
   ```

2. Install the project dependencies using uv:

   ```bash
   uv sync
   ```

### Running the Application

Launch the Streamlit app:

```bash
uv run streamlit run app.py
```

The application will open in your browser, where you can upload an image and run bee detection.

## Model

The application uses a custom-trained YOLO11 object detection model. The trained weights are stored in `best.pt` and are used to perform inference on uploaded images.

## Sample Image

The repository includes `sample_bees.jpg`, which can be used to test the application's detection capabilities.

## License

This project is licensed under the terms specified in the `LICENSE` file.
