"""坐姿监督程序的流程状态机。

整个程序只有这一个"大脑"，前端只负责显示它吐出的状态。
所有时间逻辑集中在这里，好处是容易测试——测试里可以随便造时间，不用真等。

流程：
    指导 -> 调整(5s) -> 采样(2s) -> 评估
                                  ├─ 不规范 -> 建议页 -> 用户点"调好了" -> 调整(3s) -> ...
                                  └─ 规范   -> 监督中（计时）
    监督中 -> 离开超过10秒 -> 离座提醒(悬浮计时) -> 30秒未归 -> 休息模式
    休息模式 -> 用户点"继续监督" -> 回到调整(5s)
    任意时刻 -> 退出 -> 告别页
"""

import time
from enum import Enum

import config


class State(str, Enum):
    GUIDE = "guide"            # 使用前指导
    ADJUSTING = "adjusting"    # 调整坐姿倒计时
    SAMPLING = "sampling"      # 采样并评估
    FEEDBACK = "feedback"      # 给建议，等用户点"我调好了"
    MONITORING = "monitoring"  # 监督中，计时
    AWAY = "away"              # 离座提醒中（离开 10s 触发，30s 未归则自动休息）
    RESTING = "resting"        # 休息模式，计时暂停
    FAREWELL = "farewell"      # 告别页


# 评估阶段的建议用语
ISSUE_TEXT = {
    "pitch_low": "头埋得太低了，把下巴收一收，眼睛离书本远一点",
    "shoulder": "两边肩膀不一样高，放松一下耸起来的那边",
    "torso": "身体有点往一边倒，坐正一些",
    "lean": "身体有点歪，坐正一些",
    "no_face": "没看到你的脸，把脸对准屏幕再试一次",
}

# 监督阶段的轻提示用语（要温和，不能像警报）
MONITOR_TEXT = {
    "too_close": "离桌面太近了，往后退一点",
    "pitch_low": "头太低啦，抬起来一点",
    "shoulder": "肩膀放松，别一边高一边低",
    "torso": "身体坐正，别往一边倒",
    "lean": "身体歪啦，坐正一点",
    "shift": "身体往一边歪出去了，坐回正中吧",
}


class PostureSession:
    def __init__(self):
        self._listeners = []          # 事件监听器（供桌面悬浮窗订阅，与网页互不抢占）
        self.state = State.GUIDE
        self._entered = None          # 当前状态的进入时间

        self._round = 0               # 第几次调整，0 = 首次
        self.baseline_width = None    # 规范坐姿时记录的脸宽，作为距离基线
        self.baseline_pitch = None    # 规范坐姿时记录的俯仰角，作为低头基线
        # 下面两个基线同样在"评估通过、进入监督"那一刻记录：
        # 因为每个人的身体都不对称，监督时只看"偏离自己基线多少"，不用绝对值
        self.baseline_shoulder_roll = None   # 坐正时的肩线倾角
        self.baseline_shoulder_x = None      # 坐正时的肩中点横向位置

        self._samples = []            # 采样窗口
        self._sample_start = None
        self.issues = []              # 最近一次评估的问题编号

        self.monitor_seconds = 0.0    # 本次监督累计时长
        self.sit_seconds = 0.0        # 连续坐着时长（久坐判定）
        self._last_tick = None
        self._last_sedentary = None   # 上次久坐提醒时的 sit_seconds

        self._absent_since = None
        self._away_since = None       # 进入离座提醒的时刻（用于 30 秒自动休息）
        self._violation_since = {}
        self._last_alert = {}

        # —— 本次监督的统计（给前端面板显示）——
        self.good_seconds = 0.0         # 累计坐正时长（在画面里且无违规）
        self.alert_count = 0            # 累计提醒次数
        self.best_streak = 0.0          # 最长连续坐正时长
        self._streak = 0.0              # 当前连续坐正时长

        self.events = []              # 待前端取走的提示

    # ---------------- 工具 ----------------
    @staticmethod
    def _now(now):
        return time.time() if now is None else now

    @staticmethod
    def _median(values):
        if not values:
            return 0.0
        ordered = sorted(values)
        return ordered[len(ordered) // 2]

    def _set_state(self, state: State, now: float):
        self.state = state
        self._entered = now

    def _emit(self, level: str, message: str, now: float, code: str = None):
        """level: praise 表扬 / suggest 建议 / nudge 轻提示 / gentle 温和 / farewell 告别"""
        # 提醒类（轻提示、温和提醒）都计入"提醒次数"，供统计面板显示
        if level in ("nudge", "gentle"):
            self.alert_count += 1
        self.events.append({
            "level": level,
            "message": message,
            "code": code,
            "time": now,
        })
        # 同步通知所有监听器（桌面悬浮窗）。
        # 监听器出错绝不能影响主流程，所以单独用 try 兜住。
        for fn in self._listeners:
            try:
                fn(level, message)
            except Exception:
                pass

    # ---------------- 用户操作 ----------------
    def start(self, now: float = None):
        now = self._now(now)
        self._reset_stats()      # 新一次会话，统计从零开始
        self._round = 0
        self._set_state(State.ADJUSTING, now)

    def confirm_adjusted(self, now: float = None):
        """用户在建议页点"我调好了"。"""
        now = self._now(now)
        if self.state != State.FEEDBACK:
            return
        self._round += 1
        self._set_state(State.ADJUSTING, now)

    def rest(self, now: float = None):
        """用户主动点"休息一下"。"""
        now = self._now(now)
        if self.state in (State.MONITORING, State.ADJUSTING, State.FEEDBACK, State.AWAY):
            self._go_rest(now)

    def resume(self, now: float = None):
        """用户在休息页点"继续监督"，重头开始。"""
        now = self._now(now)
        if self.state != State.RESTING:
            return
        self._reset_counters()
        self._round = 0
        self._set_state(State.ADJUSTING, now)

    def exit(self, now: float = None):
        now = self._now(now)
        self._emit("farewell", "今天就监督到这里啦，下次见！", now)
        self._reset_stats()      # 退出即本次会话结束，累计数据归零
        self._set_state(State.FAREWELL, now)

    # ---------------- 主循环 ----------------
    def tick(self, metrics: dict, now: float = None):
        now = self._now(now)
        if self._entered is None:
            self._entered = now
        if self._last_tick is None:
            self._last_tick = now

        if self.state == State.ADJUSTING:
            self._tick_adjusting(now)
        elif self.state == State.SAMPLING:
            self._tick_sampling(metrics, now)
        elif self.state == State.MONITORING:
            self._tick_monitoring(metrics, now)
        elif self.state == State.AWAY:
            self._tick_away(metrics, now)

        self._last_tick = now

    def _tick_adjusting(self, now: float):
        duration = (config.ADJUST_FIRST_SECONDS if self._round == 0
                    else config.ADJUST_LATER_SECONDS)
        if now - self._entered >= duration:
            self._samples = []
            self._sample_start = now
            self._set_state(State.SAMPLING, now)

    def _tick_sampling(self, metrics: dict, now: float):
        if metrics["face_found"]:
            self._samples.append(metrics)

        if now - self._sample_start < config.EVAL_SAMPLE_SECONDS:
            return

        # 采样结束，开始评估
        self.issues = self._evaluate(self._samples)

        if not self._samples:
            self.issues = ["no_face"]
            self._emit("suggest", ISSUE_TEXT["no_face"], now)
            self._set_state(State.FEEDBACK, now)
            return

        if self.issues:
            text = "；".join(ISSUE_TEXT[i] for i in self.issues)
            self._emit("suggest", text, now)
            self._set_state(State.FEEDBACK, now)
            return

        # 规范了：把这时的各项数值记为"个人基线"，进入监督
        self.baseline_width = self._median([s["face_width"] for s in self._samples])
        self.baseline_pitch = self._median([s["pitch"] for s in self._samples])
        rolls = [s["shoulder_roll"] for s in self._samples
                 if s.get("shoulder_roll") is not None]
        self.baseline_shoulder_roll = self._median(rolls) if rolls else None
        xs = [s["shoulder_mid_x"] for s in self._samples
              if s.get("shoulder_mid_x") is not None]
        self.baseline_shoulder_x = self._median(xs) if xs else None

        self._reset_counters()
        self._emit("praise", "坐姿很好，请保持！", now)
        self._set_state(State.MONITORING, now)

    def _evaluate(self, samples: list) -> list:
        """用中位数判断这一轮坐姿是否规范，返回问题编号列表。"""
        if not samples:
            return ["no_face"]

        pitches = [s["pitch"] for s in samples]
        shoulders = [s["shoulder_roll"] for s in samples
                     if s.get("shoulder_roll") is not None]
        torsos = [s["torso_roll"] for s in samples
                  if s.get("torso_roll") is not None]

        issues = []
        if self._median(pitches) > config.PITCH_LOW_DEG:
            issues.append("pitch_low")

        torso = self._median(torsos) if torsos else None
        shoulder = self._median(shoulders) if shoulders else None

        # 注意：这里是【评估阶段】，用绝对阈值（SHOULDER_TILT_DEG / TORSO_TILT_DEG），
        # 目的只是拦住"明显没坐正"的情况，让用户调好了再开始监督。
        # 监督阶段的灵敏判定用的是「相对基线偏差」，见 _check_violations。
        if torso is not None:
            # 髋部可见：能区分"整体侧倾"和"肩膀不平"
            if abs(torso) > config.TORSO_TILT_DEG:
                issues.append("torso")
            if shoulder is not None and abs(shoulder - torso) > config.SHOULDER_TILT_DEG:
                issues.append("shoulder")
        elif shoulder is not None:
            # 髋部被桌子挡住（坐着写作业的常态）：
            # 只能把肩线倾角当作"上半身歪"，两条合并成一条
            if abs(shoulder) > config.SHOULDER_TILT_DEG:
                issues.append("lean")

        return issues

    def _tick_monitoring(self, metrics: dict, now: float):
        dt = max(0.0, now - self._last_tick)

        if metrics["face_found"]:
            self._absent_since = None
            self.sit_seconds += dt
        else:
            # 离开座位：10 秒内当作"去拿东西"，不作任何反应
            if self._absent_since is None:
                self._absent_since = now
            elif now - self._absent_since >= config.ABSENT_IGNORE_SECONDS:
                self._enter_away(now)
                return

        # 本次监督时长：短暂离开也继续计时（用户要求）
        self.monitor_seconds += dt

        active = self._check_violations(metrics, now)

        # —— 统计"坐正时长" ——
        # 判定标准：人在画面里、且这一帧没有任何违规，才算"坐正"
        if metrics["face_found"] and not active:
            self.good_seconds += dt
            self._streak += dt
            if self._streak > self.best_streak:
                self.best_streak = self._streak
        else:
            self._streak = 0.0

        self._check_sedentary(now)

    def _enter_away(self, now: float):
        """离座超过 10 秒：先温和提醒并开始离座计时，但**不**立即暂停。

        - 30 秒内回来：收起提醒，回到监督，统计原样继承
        - 满 30 秒仍没回来：自动进入休息（等同用户点了"休息一下"）
        """
        self._emit("gentle",
                   "离开座位太久啦，需要休息就放松一下，回来点「继续监督」就好",
                   now, "leave_seat")
        self._away_since = now
        self._set_state(State.AWAY, now)

    def _tick_away(self, metrics: dict, now: float):
        dt = max(0.0, now - self._last_tick)
        self.monitor_seconds += dt          # 离座期间也计入本次监督总时长

        if metrics["face_found"]:
            # 人回来了：收起悬浮提醒，恢复监督；统计、基线全部继承
            self._absent_since = None
            self._away_since = None
            self._streak = 0.0              # 离座打断了"连续坐正"
            self._emit("praise", "欢迎回来，继续保持～", now)
            self._set_state(State.MONITORING, now)
            return

        if now - self._away_since >= config.AWAY_AUTO_REST_SECONDS:
            # 离座太久，自动进入休息（重置规则与"休息一下"按钮一致）
            self._go_rest(now)

    def _check_violations(self, metrics: dict, now: float):
        active = {}

        if metrics["face_found"]:
            # 转头时脸会变窄，距离判断不可信，跳过
            turning = abs(metrics["nose_offset"]) > config.HEAD_TURN_LIMIT
            if self.baseline_width and not turning:
                if metrics["face_width"] / self.baseline_width > config.DISTANCE_NEAR_RATIO:
                    active["too_close"] = MONITOR_TEXT["too_close"]

            # 低头判定用【相对基线】：
            # 摄像头高一点低一点、每个人习惯的头姿都不同，绝对角度容易失灵。
            # 校准通过后会记下你坐正时的 pitch，之后只看"比那时又低了多少"。
            if self.baseline_pitch is not None:
                too_low = (metrics["pitch"] - self.baseline_pitch) > config.PITCH_DELTA_DEG
            else:
                too_low = metrics["pitch"] > config.PITCH_LOW_DEG
            if too_low:
                active["pitch_low"] = MONITOR_TEXT["pitch_low"]

            torso = metrics.get("torso_roll")
            shoulder = metrics.get("shoulder_roll")

            if torso is not None:
                # 髋部可见：躯干中线是绝对的竖直参考，直接看偏离多少；
                # 肩膀不平看肩线相对躯干的偏差
                if abs(torso) > config.TORSO_TILT_DEG:
                    active["torso"] = MONITOR_TEXT["torso"]
                if shoulder is not None and abs(shoulder - torso) > config.SHOULDER_TILT_DELTA:
                    active["shoulder"] = MONITOR_TEXT["shoulder"]
            else:
                # 髋部被桌子挡住（坐着写作业的常态）：没有躯干中线参考。
                # 改用两个「相对自己基线」的量：
                #   1) 肩线倾角偏离基线多少 —— 抓"耸肩/倾斜式"不良
                #   2) 肩中点横向偏移多少   —— 抓"平移式侧弯"（肩线不斜但整边移走）
                if (shoulder is not None and self.baseline_shoulder_roll is not None
                        and abs(shoulder - self.baseline_shoulder_roll) > config.SHOULDER_TILT_DELTA):
                    active["lean"] = MONITOR_TEXT["lean"]
                mid_x = metrics.get("shoulder_mid_x")
                if (mid_x is not None and self.baseline_shoulder_x is not None
                        and abs(mid_x - self.baseline_shoulder_x) > config.SHOULDER_SHIFT_LIMIT):
                    active["shift"] = MONITOR_TEXT["shift"]

        # 状态消失就清计时
        for code in list(self._violation_since):
            if code not in active:
                del self._violation_since[code]
        for code in active:
            self._violation_since.setdefault(code, now)

        # 持续够久 + 冷却期已过，才轻轻提示一次
        for code, message in active.items():
            if now - self._violation_since[code] < config.VIOLATION_CONFIRM_SECONDS:
                continue
            last = self._last_alert.get(code)
            if last is not None and now - last < config.ALERT_COOLDOWN_SECONDS:
                continue
            self._last_alert[code] = now
            self._emit("nudge", message, now, code)

        # 返回本帧所有活跃违规，供统计"是否坐正"使用
        return active

    def _check_sedentary(self, now: float):
        if self.sit_seconds < config.SEDENTARY_SECONDS:
            return
        if (self._last_sedentary is not None
                and self.sit_seconds - self._last_sedentary < config.SEDENTARY_SECONDS):
            return
        self._last_sedentary = self.sit_seconds
        # 只温和提醒，不强行进入休息模式
        self._emit("gentle", "已经坐了一小时啦，站起来活动一下吧", now)

    def _go_rest(self, now: float):
        self._violation_since.clear()
        self._set_state(State.RESTING, now)

    def _reset_counters(self):
        """重置运行时计时与判违状态（进入监督、休息后继续时调用）。

        注意：这里**不**清空累计统计（坐正时长、提醒次数等）。
        因为用户点"休息一下"只是暂停，再继续监督时统计要接着累加，
        只有退出才算一次会话结束。
        """
        self.sit_seconds = 0.0
        self._last_sedentary = None
        self._absent_since = None
        self._away_since = None
        self._violation_since.clear()
        self._last_alert.clear()
        self._last_tick = None
        self._streak = 0.0        # 休息打断"连续"，当前这段归零；最长连续 best_streak 保留

    def _reset_stats(self):
        """清空本次会话的累计统计。只在开始和退出时调用。"""
        self.monitor_seconds = 0.0
        self.sit_seconds = 0.0
        self.good_seconds = 0.0
        self.best_streak = 0.0
        self._streak = 0.0
        self.alert_count = 0

    # ---------------- 给前端的状态快照 ----------------
    def snapshot(self, now: float = None, metrics: dict = None) -> dict:
        now = self._now(now)

        remaining = None
        if self.state == State.ADJUSTING:
            duration = (config.ADJUST_FIRST_SECONDS if self._round == 0
                        else config.ADJUST_LATER_SECONDS)
            remaining = max(0.0, duration - (now - self._entered))
        elif self.state == State.SAMPLING:
            remaining = max(0.0, config.EVAL_SAMPLE_SECONDS - (now - self._sample_start))

        away_seconds = None
        if self.state == State.AWAY and self._away_since is not None:
            away_seconds = round(now - self._away_since, 1)

        ratio = None
        if (metrics is not None and metrics["face_found"]
                and self.baseline_width):
            ratio = round(metrics["face_width"] / self.baseline_width, 2)

        # 肩部相对自己基线的实时偏差，供前端/调试显示（正=偏离方向）
        shoulder_dev = None
        shoulder_shift = None
        if metrics is not None and self.baseline_shoulder_roll is not None:
            sr = metrics.get("shoulder_roll")
            if sr is not None:
                shoulder_dev = round(sr - self.baseline_shoulder_roll, 1)
        if metrics is not None and self.baseline_shoulder_x is not None:
            mx = metrics.get("shoulder_mid_x")
            if mx is not None:
                shoulder_shift = round(mx - self.baseline_shoulder_x, 3)

        return {
            "state": self.state.value,
            "round": self._round,
            "remaining": None if remaining is None else round(remaining, 1),
            "away_seconds": away_seconds,
            "issues": self.issues,
            "issue_texts": [ISSUE_TEXT[i] for i in self.issues],
            "monitor_seconds": int(self.monitor_seconds),
            "sit_seconds": int(self.sit_seconds),
            "ratio": ratio,
            "shoulder_dev": shoulder_dev,
            "shoulder_shift": shoulder_shift,
            # —— 本次监督统计（前端面板展示）——
            "good_seconds": int(self.good_seconds),
            "alert_count": self.alert_count,
            "best_streak": int(self.best_streak),
            "current_streak": int(self._streak),
            "face_found": bool(metrics["face_found"]) if metrics else False,
        }

    def add_listener(self, fn):
        """注册事件监听器：每产生一条提示就同步调用 fn(level, message)。

        网页端靠轮询 pop_events 拿提示，桌面悬浮窗靠这个监听器实时接收，
        两条链路互不抢占，所以可以同时用网页和悬浮窗。
        """
        self._listeners.append(fn)

    def pop_events(self) -> list:
        out = self.events
        self.events = []
        return out
