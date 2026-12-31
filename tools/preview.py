"""算法调试工具：实时显示所有指标，用来校准阈值。

不参与最终产品。作用是让你在写 Web 界面之前，先确认每个数字的变化
是否符合直觉（低头时 pitch 变大？歪头时 roll 变大？肩膀一高一低时
shoulder_tilt 有变化？）。

运行：
    cd posture_guard
    python tools/preview.py

按键：
    r  重置平滑（换人测试时用）
    q  退出
"""

import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from core import metrics, posture
from core.filters import MetricsSmoother
from core.landmarks import FaceAnalyzer, PoseAnalyzer


def fmt(value, digits=2, suffix=""):
    """把可能为 None 的指标格式化成字符串。"""
    if value is None:
        return "--"
    return f"{value:.{digits}f}{suffix}"


def draw(frame, face, pose, data, baseline):
    """baseline: dict，含 shoulder_roll / shoulder_mid_x 的基线值（按 r 记录）。"""
    h, w = frame.shape[:2]

    if face is not None:
        for idx in (metrics.LEFT_CHEEK, metrics.RIGHT_CHEEK,
                    metrics.NOSE_TIP, metrics.CHIN):
            lm = face.landmarks[idx]
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (0, 220, 120), -1)

    if pose is not None:
        for idx in (posture.LEFT_SHOULDER, posture.RIGHT_SHOULDER,
                    posture.LEFT_HIP, posture.RIGHT_HIP):
            lm = pose[idx]
            if lm.visibility >= config.MIN_VISIBILITY:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (80, 180, 255), -1)

        # ---- 可视化"身体中线" ----
        ls, rs = pose[posture.LEFT_SHOULDER], pose[posture.RIGHT_SHOULDER]
        if ls.visibility >= config.MIN_VISIBILITY and rs.visibility >= config.MIN_VISIBILITY:
            p1 = (int(ls.x * w), int(ls.y * h))
            p2 = (int(rs.x * w), int(rs.y * h))
            cv2.line(frame, p1, p2, (0, 200, 255), 2)      # 肩线（橙）
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            cv2.line(frame, mid, (mid[0], min(mid[1] + 180, h - 2)),
                     (0, 220, 120), 2)                      # 竖直参考（绿）
            cv2.circle(frame, mid, 5, (0, 220, 120), -1)

        # 如果髋部也看得见，把真正的躯干中线也画出来（青色虚线）
        lh, rh = pose[posture.LEFT_HIP], pose[posture.RIGHT_HIP]
        if (ls.visibility >= config.MIN_VISIBILITY and rs.visibility >= config.MIN_VISIBILITY
                and lh.visibility >= config.MIN_VISIBILITY and rh.visibility >= config.MIN_VISIBILITY):
            shoulder_mid = ((int(ls.x * w) + int(rs.x * w)) // 2,
                            (int(ls.y * h) + int(rs.y * h)) // 2)
            hip_mid = ((int(lh.x * w) + int(rh.x * w)) // 2,
                       (int(lh.y * h) + int(rh.y * h)) // 2)
            cv2.line(frame, shoulder_mid, hip_mid, (255, 200, 0), 2)

    torso = data.get("torso_roll")
    shoulder = data.get("shoulder_roll")
    mid_x = data.get("shoulder_mid_x")

    # 下面两个「偏离基线」就是监督阶段真正用来判定的量，对着它们调阈值最直观
    dev = shift = None
    if shoulder is not None and baseline.get("roll") is not None:
        dev = shoulder - baseline["roll"]
    if mid_x is not None and baseline.get("x") is not None:
        shift = mid_x - baseline["x"]

    lines = [
        f"face : {'yes' if data['face_found'] else 'no'}",
        f"pitch: {fmt(data['pitch'], 1, ' deg')}   (> {config.PITCH_LOW_DEG:.0f} 算头太低)",
        f"torso: {fmt(torso, 1, ' deg')}   (> {config.TORSO_TILT_DEG:.0f} 评估拦截)",
        f"shldr: {fmt(shoulder, 1, ' deg')}  偏离基线 {fmt(dev, 1)}  (> {config.SHOULDER_TILT_DELTA} 报)",
        f"mid_x: {fmt(mid_x, 3)}  平移 {fmt(shift, 3)}  (> {config.SHOULDER_SHIFT_LIMIT} 报平移)",
        f"nose : {data['nose_offset']:+.3f}   (> {config.HEAD_TURN_LIMIT} 算转头)",
        "按 r 把当前姿势记为基线，按 q 退出",
    ]
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, 24 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def main():
    cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("打不开摄像头。检查是否被占用，或把 config.py 的 CAMERA_INDEX 改成 1。")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    smoother = MetricsSmoother()
    baseline = {"roll": None, "x": None}   # 按 r 记录当前姿势为基线

    with FaceAnalyzer() as face_analyzer, PoseAnalyzer() as pose_analyzer:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            face = face_analyzer.detect(frame)
            pose = pose_analyzer.detect(frame)
            data = metrics.extract(face, pose, frame)
            data = smoother.apply(data)

            frame = draw(frame, face, pose, data, baseline)
            cv2.imshow("Posture Guard - 指标调试", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                # 把当前帧的肩线倾角和肩中点位置记为基线，之后显示的就是"偏离多少"
                smoother.reset()
                baseline["roll"] = data.get("shoulder_roll")
                baseline["x"] = data.get("shoulder_mid_x")
                print(f"已记录基线：roll={baseline['roll']}, mid_x={baseline['x']}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
