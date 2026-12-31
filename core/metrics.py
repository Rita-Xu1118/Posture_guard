"""把 478 个关键点换算成我们真正关心的几个数字。

这是整个项目"算法"的核心：
我们不需要人脸的所有点，只需要
    1. 脸有多宽  —— 判断离屏幕远近
    2. 眼睛连线倾斜多少度 —— 判断有没有歪头
    3. 脸在画面里的高低 —— 判断有没有趴太下去
    4. 画面平均亮度 —— 判断光线够不够

关键点编号来自 MediaPipe 官方 Face Mesh 拓扑，直接查表用即可。
"""

import math

import cv2
import numpy as np

import config
from core import posture

# ---------------- 用到的人脸关键点编号 ----------------
LEFT_CHEEK = 234      # 画面左边脸颊（脸最宽处左侧）
RIGHT_CHEEK = 454     # 画面右边脸颊（脸最宽处右侧）
LEFT_EYE_OUTER = 33   # 左眼外眼角
LEFT_EYE_INNER = 133  # 左眼内眼角
RIGHT_EYE_INNER = 362 # 右眼内眼角
RIGHT_EYE_OUTER = 263 # 右眼外眼角
NOSE_TIP = 1          # 鼻尖
FOREHEAD = 10         # 额头正中
CHIN = 152            # 下巴尖


def face_width(landmarks) -> float:
    """脸宽，归一化到 0~1。

    人越往摄像头凑，脸在画面里越大，这个值就越大。
    这就是我们判断"离屏幕太近"的依据。
    """
    left_x = landmarks[LEFT_CHEEK].x
    right_x = landmarks[RIGHT_CHEEK].x
    return abs(right_x - left_x)


def face_center_y(landmarks) -> float:
    """人脸中心的纵向位置，0 = 画面顶端，1 = 画面底端。"""
    top = landmarks[FOREHEAD].y
    bottom = landmarks[CHIN].y
    return (top + bottom) / 2.0


def eye_centers(landmarks):
    """返回左右眼中心坐标 ((lx, ly), (rx, ry))，由内外眼角取平均得到。"""
    lx = (landmarks[LEFT_EYE_OUTER].x + landmarks[LEFT_EYE_INNER].x) / 2.0
    ly = (landmarks[LEFT_EYE_OUTER].y + landmarks[LEFT_EYE_INNER].y) / 2.0
    rx = (landmarks[RIGHT_EYE_INNER].x + landmarks[RIGHT_EYE_OUTER].x) / 2.0
    ry = (landmarks[RIGHT_EYE_INNER].y + landmarks[RIGHT_EYE_OUTER].y) / 2.0
    return (lx, ly), (rx, ry)


def roll_deg(landmarks, width: float, height: float) -> float:
    """头部左右倾斜角度（度）。眼睛连线水平时为 0，歪头时绝对值变大。

    注意：归一化坐标里 x 是按画面宽度归一、y 是按高度归一，
    直接 atan2 算出来的不是真实角度（画面不是正方形时误差可达 30%）。
    所以必须先乘回像素尺寸，再算角度，这样换分辨率也不用重调阈值。
    """
    (lx, ly), (rx, ry) = eye_centers(landmarks)
    dx = (rx - lx) * width
    dy = (ry - ly) * height
    return math.degrees(math.atan2(dy, dx))


def nose_offset(landmarks) -> float:
    """鼻尖偏向哪一侧，范围 -1 ~ 1，正对镜头时接近 0。

    算法：比较"鼻尖到左颊的距离"和"鼻尖到右颊的距离"，取差除以和。
    为什么不用"鼻尖减两颊中点"？因为那样对关键点的左右不对称很敏感，
    正脸时也可能算出 0.15 的假偏移（实测踩过这个坑）。
    距离差除以距离和是自归一化的，永远在 -1~1，正脸必为 0。
    """
    left_x = landmarks[LEFT_CHEEK].x
    right_x = landmarks[RIGHT_CHEEK].x
    nose_x = landmarks[NOSE_TIP].x

    d_left = abs(nose_x - left_x)
    d_right = abs(right_x - nose_x)
    total = d_left + d_right
    if total < 1e-6:
        return 0.0
    return (d_right - d_left) / total



def extract(face, pose, bgr_frame) -> dict:
    """把一帧的所有指标汇总成一个字典。

    face 是 FaceResult 或 None，pose 是 33 点列表或 None。
    调用方（会话状态机、前端接口）只需要认这个字典。
    """
    height, width = bgr_frame.shape[:2]
    data = {
        "face_found": face is not None,
        "face_width": 0.0,
        "center_y": 0.0,
        "roll_deg": 0.0,
        "nose_offset": 0.0,
        "pitch": 0.0,
        "yaw": 0.0,
        "shoulder_roll": None,
        "torso_roll": None,
    }

    if face is not None:
        lm = face.landmarks
        data["face_width"] = face_width(lm)
        data["center_y"] = face_center_y(lm)
        data["roll_deg"] = roll_deg(lm, width, height)
        data["nose_offset"] = nose_offset(lm)
        # PITCH_SIGN 用来在实测发现方向反了时一键翻转，不用改算法
        data["pitch"] = face.pitch * config.PITCH_SIGN
        data["yaw"] = face.yaw

    # 肩膀和躯干指标来自姿态模型，可能为 None（被桌子挡住或人不在）
    data.update(posture.extract(pose, width, height))
    return data
