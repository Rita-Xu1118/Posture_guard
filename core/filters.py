"""数据平滑。

为什么要平滑？
MediaPipe 每一帧的关键点都会有轻微抖动，直接拿单帧算出来的脸宽会
上下跳 5% 左右，导致"距离比"在临界值附近反复横跳，提醒跟着乱闪。

指数滑动平均（EMA）的做法：
    新值 = α × 本帧测量值 + (1-α) × 上一次的平滑值
α 越大越"跟手"，越小越"稳"。0.35 是一个不错的平衡。
"""

import config


class EmaSmoother:
    """单变量指数滑动平均。"""

    def __init__(self, alpha: float = config.SMOOTH_ALPHA):
        self.alpha = alpha
        self.value = None

    def update(self, x):
        # 偶尔一帧关键点丢失会传 None，此时保持上一个有效值，
        # 不要让缺口打断平滑曲线（否则 4 秒违规计时会被反复清零）
        if x is None:
            return self.value
        if self.value is None:
            self.value = x          # 第一帧直接采用
        else:
            self.value = self.alpha * x + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self):
        self.value = None


class MetricsSmoother:
    """对一帧的指标字典做平滑，返回新的字典。

    平滑所有会抖动、且要参与"持续 N 秒"判定的量：
        脸宽、歪头角、肩线倾角、肩中点横向位置。
    不平滑亮度（变化慢）。
    为什么肩部也要平滑？
        原始肩线角会 ±1° 抖动，若刚好在阈值附近，会导致"违规→恢复→违规"反复，
        4 秒计时被反复清零，永远凑不够——表现就是"不灵敏"。平滑后曲线稳定，计时能累积。
    """

    def __init__(self, alpha: float = config.SMOOTH_ALPHA):
        self._width = EmaSmoother(alpha)
        self._roll = EmaSmoother(alpha)
        self._shoulder = EmaSmoother(alpha)
        self._shoulder_x = EmaSmoother(alpha)

    def apply(self, metrics: dict) -> dict:
        if metrics["face_found"]:
            metrics["face_width"] = self._width.update(metrics["face_width"])
            metrics["roll_deg"] = self._roll.update(metrics["roll_deg"])
        # 肩部指标来自姿态模型，与脸独立；用 .get 兼容缺字段的旧调用
        if "shoulder_roll" in metrics:
            metrics["shoulder_roll"] = self._shoulder.update(metrics.get("shoulder_roll"))
        if "shoulder_mid_x" in metrics:
            metrics["shoulder_mid_x"] = self._shoulder_x.update(metrics.get("shoulder_mid_x"))
        return metrics

    def reset(self):
        self._width.reset()
        self._roll.reset()
        self._shoulder.reset()
        self._shoulder_x.reset()
