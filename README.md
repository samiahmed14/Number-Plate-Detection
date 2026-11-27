# Number Plate Detection

Detect vehicle license plates in photos and live webcam footage, then read the characters with EasyOCR. The project uses an SSD MobileNet V2 FPNLite detector fine-tuned from a COCO-pretrained model for a single class, `licence`. OpenCV handles image loading, webcam capture, and saving cropped plates.

The repository includes trained TensorFlow checkpoints, sample plate crops, and example OCR results.

## Project files

| File or folder | Purpose |
| --- | --- |
| [1. Image Collection.ipynb](1.%20Image%20Collection.ipynb) | Capture images and launch LabelImg for annotation. |
| [2. Training and Detection.ipynb](2.%20Training%20and%20Detection.ipynb) | Prepare training data, train and evaluate the detector, and run detection and OCR. |
| [Tensorflow/workspace/models/my_ssd_mobnet/](Tensorflow/workspace/models/my_ssd_mobnet/) | Trained checkpoints and the detector’s pipeline configuration. |
| [Detection_images/](Detection_images/) | Example plate crops saved during detection. |
| [detection_results.csv](detection_results.csv) | Example OCR results from still images. |
| [realtime_results.csv](realtime_results.csv) | Example OCR results from webcam footage. |

## Setup

Clone the repository, create a virtual environment, and install Jupyter and the image-processing dependencies.

```sh
git clone https://github.com/samiahmed14/Number-Plate-Detection.git
cd Number-Plate-Detection
python -m venv .venv
source .venv/bin/activate
python -m pip install notebook wget opencv-python easyocr numpy matplotlib
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` to activate the environment.

Install TensorFlow 2 and the TensorFlow Object Detection API in the same environment. The training notebook includes API setup and verification cells. It was developed with Python 3.9.7 and targets TensorFlow 2.7. Its setup commands are written for Windows or Debian/Ubuntu. On macOS, use a native `protoc` on your `PATH` and adapt the installation commands for your platform.

Start Jupyter from the activated environment.

```sh
python -m notebook
```

## Run detection with the included checkpoint

1. Open **2. Training and Detection.ipynb**. Run **Setup Paths** and **Create Label Map**.
2. Run **Load Train Model From Checkpoint** to restore `ckpt-7` using the included `pipeline.config`. Skip the training and model-config copy cells when using this checkpoint.
3. In **Detect from an Image**, set `IMAGE_PATH` to a vehicle photo of your choice. The default `Cars417.png` is absent from the repository.
4. Once the model detects a plate, run the OCR and **Save Results** cells. The OCR helper processes the first plate that passes the detection threshold.
5. To use a webcam, run **Real Time Detections from your Webcam** after loading the detector, initializing `category_index`, and running the OCR and save helper cells. The notebook opens camera index `0` in a local OpenCV window. Press `q` in that window to stop.

The notebook saves cropped plates in `Detection_images/` and appends the crop filename and recognized text to `detection_results.csv` or `realtime_results.csv`. An empty list means the OCR filter accepted no text.

## Train on your own images

1. Collect vehicle photos. If you use **1. Image Collection.ipynb**, replace the placeholder gesture labels with `licence` before capturing images.
2. Draw a bounding box around each plate in LabelImg. Save annotations as Pascal VOC XML and use `licence` as the class name.
3. Place each image and its matching XML file together in `Tensorflow/workspace/images/train/` or `Tensorflow/workspace/images/test/`.
4. In **2. Training and Detection.ipynb**, run the setup and pretrained-model download cells. Generate the label map and TFRecords, update the pipeline configuration, then run training and evaluation.

The training notebook also includes optional export cells for TensorFlow SavedModel, TensorFlow.js, and TensorFlow Lite.
