"""几何计算的回归测试。

修复过的两个 bug 都在这里锁死，防止以后改代码又踩回去：
    1. 肩线倾角没归一化，面对面时算出 ±180 的假值
    2. 鼻尖偏移用"减中点"，正脸也能算出 0.15 的假偏移

运行：
    python tests/test_geometry.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import metrics, posture


class Point:
    """模拟 MediaPipe 的关键点对象。"""

    def __init__(self, x, y, visibility=0.9):
        self.x = x
        self.y = y
        self.visibility = visibility


def make_pose(left_shoulder, right_shoulder, left_hip=None, right_hip=None):
    """造一份 33 个点的姿态数据，只填我们关心的四个点。"""
    pose = [Point(0.5, 0.5) for _ in range(33)]
    pose[posture.LEFT_SHOULDER] = left_shoulder
    pose[posture.RIGHT_SHOULDER] = right_shoulder
    pose[posture.LEFT_HIP] = left_hip or Point(0.5, 0.9, visibility=0.1)
    pose[posture.RIGHT_HIP] = right_hip or Point(0.5, 0.9, visibility=0.1)
    return pose


W, H = 640, 480


def test_level_shoulders_zero_angle():
    """双肩水平时，无论左右肩谁在画面哪一侧，都应该是 0 度。"""
    # 人的左肩在画面右侧，右肩在画面左侧 —— 这是面对镜头的常态
    pose = make_pose(Point(0.7, 0.50), Point(0.3, 0.50))
    assert abs(posture.shoulder_roll_deg(pose, W, H)) < 0.5


def test_tilted_shoulders_small_angle():
    """一侧低一点，应得到小角度，而不是 178 度。"""
    pose = make_pose(Point(0.7, 0.50), Point(0.3, 0.52))
    angle = posture.shoulder_roll_deg(pose, W, H)
    assert -10 < angle < 0, f"应该是一个小负数，实际 {angle}"


def test_torso_none_when_hips_hidden():
    """髋部被桌子挡住（可见度低）时，躯干指标必须返回 None，不能瞎算。"""
    pose = make_pose(
        Point(0.7, 0.50), Point(0.3, 0.50),
        Point(0.7, 0.9, visibility=0.05),
        Point(0.3, 0.9, visibility=0.05),
    )
    assert posture.torso_roll_deg(pose, W, H) is None


def make_face(nose_x, left_x=0.40, right_x=0.60):
    """造一份人脸关键点，只填鼻尖和两颊。"""
    lm = [Point(0.5, 0.5) for _ in range(478)]
    lm[metrics.LEFT_CHEEK] = Point(left_x, 0.5)
    lm[metrics.RIGHT_CHEEK] = Point(right_x, 0.5)
    lm[metrics.NOSE_TIP] = Point(nose_x, 0.5)
    return lm


def test_nose_centered_is_zero():
    """鼻子在正中时应为 0，不能因为关键点不对称就冒出 0.15。"""
    assert abs(metrics.nose_offset(make_face(0.50))) < 1e-6


def test_nose_turned_is_large():
    """鼻尖偏向一侧时应明显偏离 0。"""
    offset = metrics.nose_offset(make_face(0.56))
    assert abs(offset) > 0.2


def main():
    tests = [
        test_level_shoulders_zero_angle,
        test_tilted_shoulders_small_angle,
        test_torso_none_when_hips_hidden,
        test_nose_centered_is_zero,
        test_nose_turned_is_large,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\n全部 {len(tests)} 个测试通过")


if __name__ == "__main__":
    main()
