"""基线校准。

问题：摄像头分辨率、坐的位置、桌子高度，每个人都不同。
      如果直接规定"脸宽超过 0.20 就算太近"，换个人就全废了。

解法：让用户先"坐正"，采集 3 秒的脸宽，取中位数作为个人基线。
      之后所有判断都用「当前脸宽 ÷ 基线」这个比值，与相机和距离无关。

这个设计避免了相机标定，是实现上最省事、也最稳的做法。
"""

from collections import deque


class Baseline:
    def __init__(self, sample_count: int = 45):
        # 采集最近 N 个样本，满了自动丢掉最旧的
        self._samples = deque(maxlen=sample_count)
        self.value = None

    def add(self, face_width: float):
        """校准时每帧调用一次。没检测到人脸（0）的样本要丢掉。"""
        if face_width > 0:
            self._samples.append(face_width)

    def finish(self):
        """采集结束后调用，用中位数定基线（比平均数更抗抖动）。"""
        if not self._samples:
            return None
        ordered = sorted(self._samples)
        self.value = ordered[len(ordered) // 2]
        return self.value

    def reset(self):
        self._samples.clear()
        self.value = None

    @property
    def is_ready(self) -> bool:
        return self.value is not None and self.value > 0

    def ratio(self, face_width: float) -> float:
        """当前脸宽相对基线的倍数。1.0 = 和校准坐姿一样远。"""
        if not self.is_ready or face_width <= 0:
            return 0.0
        return face_width / self.value
