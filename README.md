# Object Classifier + Custom Registry

A computer vision project built for practice.

Detects objects in real time using MobileNet-SSD (CNN-based). Also lets you register custom objects by name — draw a box around your subject, name it, and the app recognises it in future frames using ORB feature matching. Registry saves to a local JSON file and persists between sessions.

## First Run
The script auto-downloads two model files (~23MB total) on first run. Internet connection required once.

## Run
pip install opencv-python numpy Pillow

python object_classifier.py
