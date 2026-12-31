"""MediaPipe 检测器封装：人脸 + 人体姿态。

对外只暴露两个类：
    FaceAnalyzer  -> 给一张 BGR 图，返回脸部关键点 + 头部 3D 姿态角
    PoseAnalyzer  -> 给一张 BGR 图，返回 33 个人体关键点（用于肩膀和躯干）

把 MediaPipe 藏在两个小类里，好处是后面的代码不需要知道 MediaPipe 的存在。
"""

import math
import os
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACE_MODEL = os.path.join(BASE_DIR, "models", "face_landmarker.task")
POSE_MODEL = os.path.join(BASE_DIR, "models", "pose_landmarker_lite.task")


@dataclass
class FaceResult:
    """人脸检测结果：关键点 + 头部姿态。"""
    landmarks: list
    pitch: float   # 俯仰角：正负方向以实测为准，可用 config.PITCH_SIGN 翻转
    yaw: float     # 左右转头


def _euler_from_matrix(matrix) -> tuple:
    """从 4x4 变换矩阵里取出欧拉角（度）。"""
    r = np.asarray(matrix)[:3, :3]
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    yaw = math.degrees(math.atan2(-r[2, 0], math.hypot(r[2, 1], r[2, 2])))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return pitch, yaw, roll


class FaceAnalyzer:
    def __init__(self, model_path: str = FACE_MODEL):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"找不到模型：{model_path}，请先运行 tools/download_model.py")

        options = vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,  # 连续帧用 VIDEO，帧间会做跟踪，更稳
            num_faces=1,
            output_facial_transformation_matrixes=True,  # 打开它才有头部 3D 姿态
            # 把三项置信度从默认的 0.5 降到 0.4：
            # 头发、眼镜、侧脸遮挡时模型更容易"放弃"检测，
            # 调低门槛能让它继续跟踪，代价是极少数情况下可能多认出一个脸，
            # 但本项目 num_faces=1，影响可控。
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def detect(self, bgr_frame: np.ndarray):
        """返回 FaceResult；没检测到人脸时返回 None。"""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)   # 必须内存连续，否则 MediaPipe 报错

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._timestamp_ms += 33   # VIDEO 模式要求时间戳严格递增
        result = self._landmarker.detect_for_video(mp_image, self._timestamp_ms)

        if not result.face_landmarks:
            return None

        pitch = yaw = 0.0
        if result.facial_transformation_matrixes:
            pitch, yaw, _ = _euler_from_matrix(result.facial_transformation_matrixes[0])

        return FaceResult(result.face_landmarks[0], pitch, yaw)

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class PoseAnalyzer:
    def __init__(self, model_path: str = POSE_MODEL):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"找不到模型：{model_path}，请先运行 tools/download_model.py")

        options = vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def detect(self, bgr_frame: np.ndarray):
        """返回 33 个关键点组成的列表；没检测到人时返回 None。"""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._timestamp_ms += 33
        result = self._landmarker.detect_for_video(mp_image, self._timestamp_ms)

        if not result.pose_landmarks:
            return None
        return result.pose_landmarks[0]

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
