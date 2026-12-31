"""人体姿态指标：肩膀高低、躯干倾斜。

两个都输出**角度（度）**，而不是归一化比例。
原因：角度与画面分辨率无关，换摄像头不用重新调阈值。

为什么是"躯干倾斜"而不是"脊柱侧弯"？
    2D 单摄像头无法判断脊柱侧弯（医学上靠前屈试验 + X 光）。
    但"肩中点与髋中点的连线偏离竖直多少度"可以可靠测出来，
    它反映"身体往一边倒"，对坐姿提醒已经够用。
    报告里必须写明：这是姿态提示，不是医学诊断。
"""

import math

import config

# MediaPipe Pose 的关键点编号
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24


def _visible(*points) -> bool:
    """所有点的可见度都够高，才认为这一帧可信。"""
    return all(p.visibility >= config.MIN_VISIBILITY for p in points)


def shoulder_roll_deg(pose, width: float, height: float):
    """肩线相对水平线的倾角（度），范围 (-90, 90]。

    正值表示一侧低、负值表示另一侧低，具体方向取决于左右肩在画面里的位置。

    注意：这里必须把角度归一化到 (-90, 90]。
    因为 11 号点是"人的左肩"，面对镜头时它在画面右侧，
    直接用 atan2 算会得到接近 ±180 的假值。
    肩线是一条无方向的线，两种朝向应该给出同一个倾斜角。
    """
    ls, rs = pose[LEFT_SHOULDER], pose[RIGHT_SHOULDER]
    if not _visible(ls, rs):
        return None
    dx = (rs.x - ls.x) * width
    dy = (rs.y - ls.y) * height
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return None

    angle = math.degrees(math.atan2(dy, dx))
    if angle > 90:
        angle -= 180
    elif angle <= -90:
        angle += 180
    return angle


def torso_roll_deg(pose, width: float, height: float):
    """躯干偏离竖直方向的角度（度）。

    做法：取两肩中点和两髋中点，看"肩中点 -> 髋中点"这条线
    偏离竖直多少度。完全坐正时接近 0，身体往一边倒时绝对值变大。
    """
    ls, rs = pose[LEFT_SHOULDER], pose[RIGHT_SHOULDER]
    lh, rh = pose[LEFT_HIP], pose[RIGHT_HIP]
    if not _visible(ls, rs, lh, rh):
        return None

    shoulder_x = (ls.x + rs.x) / 2.0
    shoulder_y = (ls.y + rs.y) / 2.0
    hip_x = (lh.x + rh.x) / 2.0
    hip_y = (lh.y + rh.y) / 2.0

    dx = (hip_x - shoulder_x) * width
    dy = (hip_y - shoulder_y) * height
    if abs(dy) < 1e-6:
        return None
    return math.degrees(math.atan2(dx, dy))


def extract(pose, width: float, height: float) -> dict:
    """把姿态指标打包成字典；没人或不可信时对应项为 None。

    额外输出 shoulder_mid_x 和 shoulder_span：
        shoulder_mid_x — 两肩中点的横向位置（归一化 0~1，0=画面左）
        shoulder_span  — 两肩在画面里的横向跨度（归一化），可作位移的标尺
    为什么需要它们？
        "平移式侧弯"（脊柱向一侧凸、整边肩膀往外走）不会改变肩线的倾角，
        只会让肩中点横向移动。光测角度抓不到这种不良，必须测位置。
    """
    if pose is None:
        return {"shoulder_roll": None, "torso_roll": None,
                "shoulder_mid_x": None, "shoulder_span": None}

    mid_x = span = None
    ls, rs = pose[LEFT_SHOULDER], pose[RIGHT_SHOULDER]
    if _visible(ls, rs):
        mid_x = (ls.x + rs.x) / 2.0
        span = abs(rs.x - ls.x)

    return {
        "shoulder_roll": shoulder_roll_deg(pose, width, height),
        "torso_roll": torso_roll_deg(pose, width, height),
        "shoulder_mid_x": mid_x,
        "shoulder_span": span,
    }
