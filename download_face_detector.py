"""Download the OpenCV ResNet-SSD face detector files into ./models (run once)."""
import os
import urllib.request

FILES = {
    "deploy.prototxt":
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel":
        "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
}

os.makedirs("models", exist_ok=True)
for name, url in FILES.items():
    dest = os.path.join("models", name)
    if os.path.exists(dest):
        print(f"Already have {dest}")
        continue
    print(f"Downloading {name} ...")
    urllib.request.urlretrieve(url, dest)
print("Done.")
