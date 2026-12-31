"""模型下载脚本。

MediaPipe 1.x 的 Tasks API 不带模型权重，需要单独下载 .task 文件。
运行一次即可，模型会存到 models/face_landmarker.task。

    python tools/download_model.py
"""

import os
import urllib.request

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

TARGET = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "face_landmarker.task",
)


def main():
    os.makedirs(os.path.dirname(TARGET), exist_ok=True)
    if os.path.exists(TARGET):
        size = os.path.getsize(TARGET) / 1024 / 1024
        print(f"模型已存在：{TARGET}（{size:.1f} MB），跳过下载")
        return

    print("正在下载人脸关键点模型（约 3.7 MB）...")
    urllib.request.urlretrieve(MODEL_URL, TARGET)
    size = os.path.getsize(TARGET) / 1024 / 1024
    print(f"下载完成：{TARGET}（{size:.1f} MB）")


if __name__ == "__main__":
    main()
