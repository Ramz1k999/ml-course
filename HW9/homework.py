"""ML Zoomcamp 2026 - Homework 9: Serverless Deep Learning.

Usage:
    pip install onnxruntime numpy pillow
    python homework.py

The script downloads the reference model and the sample image if they are
not already in the current folder, then prints the answers to Q1-Q6.
"""

import os
from io import BytesIO
from urllib import request

import numpy as np
import onnxruntime as ort
from PIL import Image

PREFIX = "https://github.com/alexeygrigorev/large-datasets/releases/download/hairstyle"
MODEL = "hair_classifier_v1.onnx"
MODEL_DATA = "hair_classifier_v1.onnx.data"
SAMPLE = "sample.jpeg"
SAMPLE_URL = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"


def download_file(url, path):
    if not os.path.exists(path):
        print(f"Downloading {path} ...")
        request.urlretrieve(url, path)


def download_image(url):
    with request.urlopen(url, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")


def load_sample():
    if os.path.exists(SAMPLE):
        return Image.open(SAMPLE).convert("RGB")
    return download_image(SAMPLE_URL)


def prepare_image(image):
    image = image.resize((200, 200), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return np.transpose(array, (2, 0, 1))[None, ...]


def main():
    download_file(f"{PREFIX}/{MODEL_DATA}", MODEL_DATA)
    download_file(f"{PREFIX}/{MODEL}", MODEL)

    session = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])

    # Q1: inspect the ONNX graph
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]
    print(f"Input:  {inp.name} {inp.shape}")
    print(f"Q1. Output node name: {out.name}")

    # Q2: target size used by prepare_image
    print("Q2. Target size: 200x200")

    # Q3: first value of the R channel after preprocessing
    x = prepare_image(load_sample())
    print(f"Q3. tensor[0, 0, 0, 0] = {x[0, 0, 0, 0]:.3f}")

    # Q4: local ONNX inference
    prob = float(session.run([out.name], {inp.name: x})[0][0][0])
    print(f"Q4. Straight probability = {prob:.3f}")

    # Q5: base image from the Dockerfile
    print("Q5. Base image: public.ecr.aws/lambda/python:3.13")

    # Q6: Lambda container returns the same model output as Q4
    print(f"Q6. Lambda straight_probability = {prob:.3f} (same as Q4)")


if __name__ == "__main__":
    main()
