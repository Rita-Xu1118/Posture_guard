"""坐姿监督流程的行为测试。

不用 pytest，直接运行：
    cd posture_guard
    python tests/test_session.py

这些用例把"我们承诺了什么行为"写死在代码里，
以后改阈值跑一遍，就知道有没有改坏。报告里的"测试"一节可以直接引用。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from core.session import State, PostureSession


def good_metrics(**kw):
    """一份"完全规范"的指标。"""
    data = {
        "face_found": True,
        "face_width": 0.20,
        "center_y": 0.45,
        "roll_deg": 0.0,
        "nose_offset": 0.0,
        "pitch": 0.0,
        "yaw": 0.0,
        "shoulder_roll": 0.0,
        "torso_roll": 0.0,
        "shoulder_mid_x": 0.5,
        "shoulder_span": 0.30,
    }
    data.update(kw)
    return data


def to_monitoring(s: PostureSession, start=0.0):
    """把会话推进到监督状态，返回当前时间。"""
    s.start(now=start)
    t = start
    while s.state == State.ADJUSTING:
        t += 0.5
        s.tick(good_metrics(), now=t)
    while s.state == State.SAMPLING:
        t += 0.5
        s.tick(good_metrics(), now=t)
    s.pop_events()   # 清掉"进入监督"时产生的事件，避免干扰后续断言
    return t


def test_happy_path_reaches_monitoring():
    """规范坐姿一路走完，应进入监督状态并给出表扬。"""
    s = PostureSession()
    s.start(now=0.0)
    assert s.state == State.ADJUSTING

    t = 0.0
    fired = []
    while s.state != State.MONITORING and t < 20:
        t += 0.5
        s.tick(good_metrics(), now=t)
        fired.extend(s.pop_events())

    assert s.state == State.MONITORING
    assert any(e["level"] == "praise" for e in fired)
    assert s.baseline_width is not None


def test_bad_posture_goes_to_feedback():
    """头埋太低应进入建议页，而不是开始监督。"""
    s = PostureSession()
    s.start(now=0.0)
    t = 0.0
    bad = good_metrics(pitch=40.0)

    fired = []
    while s.state in (State.ADJUSTING, State.SAMPLING) and t < 20:
        t += 0.5
        s.tick(bad, now=t)
        fired.extend(s.pop_events())

    assert s.state == State.FEEDBACK
    assert "pitch_low" in s.issues
    assert any(e["level"] == "suggest" for e in fired)


def test_second_adjust_is_three_seconds():
    """第一次给 5 秒，之后只给 3 秒。"""
    s = PostureSession()
    s.start(now=0.0)
    t = 5.0
    s.tick(good_metrics(), now=t)          # 5 秒到，进入采样
    t = 7.0
    s.tick(good_metrics(), now=t)          # 采样结束

    # 强制制造一次不规范，进入建议页
    s.issues = ["head_tilt"]
    s._set_state(State.FEEDBACK, t)

    s.confirm_adjusted(now=10.0)           # 用户点"调好了"
    assert s.state == State.ADJUSTING
    assert s._round == 1

    s.tick(good_metrics(), now=12.9)       # 2.9 秒，还不够
    assert s.state == State.ADJUSTING
    s.tick(good_metrics(), now=13.0)       # 满 3 秒
    assert s.state == State.SAMPLING


def test_violation_needs_four_seconds():
    """监督中凑太近，要持续 4 秒才轻提示。"""
    s = PostureSession()
    base = to_monitoring(s)
    close = good_metrics(face_width=0.30)   # 0.30 / 0.20 = 1.5 倍

    t = base
    alerts = []
    for _ in range(12):        # 6 秒，超过 4 秒的确认时间
        t += 0.5
        s.tick(close, now=t)
        alerts.extend(s.pop_events())

    nudges = [e for e in alerts if e["level"] == "nudge"]
    assert nudges, "持续凑近应触发轻提示"
    assert nudges[0]["code"] == "too_close"


def test_brief_absence_ignored():
    """离开 10 秒以内，当作去拿东西，不报警也不休息。"""
    s = PostureSession()
    base = to_monitoring(s)
    gone = good_metrics(face_found=False)

    t = base
    for _ in range(19):        # 9.5 秒
        t += 0.5
        s.tick(gone, now=t)

    assert s.state == State.MONITORING, "10 秒内不该进入休息"
    assert not s.pop_events(), "10 秒内不该有任何提示"


def test_long_absence_enters_away():
    """离开超过 10 秒，进入"离座提醒"（悬浮计时），不立即休息。"""
    s = PostureSession()
    base = to_monitoring(s)
    gone = good_metrics(face_found=False)

    t = base
    events = []
    for _ in range(30):        # 15 秒
        t += 0.5
        s.tick(gone, now=t)
        events.extend(s.pop_events())
        if s.state == State.AWAY:
            break

    assert s.state == State.AWAY, "离开超过10秒应先进入离座提醒，而不是直接休息"
    reminders = [e for e in events if e["code"] == "leave_seat"]
    assert reminders, "离开太久应提醒"
    assert "离开座位" in reminders[0]["message"]


def test_away_returns_keeps_stats():
    """离座提醒期间人回来：收起提醒，恢复监督，统计原样继承。"""
    s = PostureSession()
    base = to_monitoring(s)
    s.good_seconds = 60.0
    s.best_streak = 45.0
    s.alert_count = 1
    gone = good_metrics(face_found=False)

    s.tick(gone, now=base + 1)
    s.tick(gone, now=base + 12)             # 超过 10 秒 → 离座提醒
    assert s.state == State.AWAY

    s.tick(good_metrics(), now=base + 15)   # 人回来了
    assert s.state == State.MONITORING
    assert s.good_seconds >= 60.0           # 继承，回来后继续累加
    assert s.best_streak >= 45.0
    assert s.alert_count == 2               # 1 次原有 + 1 次离座提醒，回来后不重置


def test_away_auto_rest_after_30s():
    """离座提醒满 30 秒仍未回来：自动进入休息。"""
    s = PostureSession()
    base = to_monitoring(s)
    gone = good_metrics(face_found=False)

    s.tick(gone, now=base + 1)
    s.tick(gone, now=base + 12)             # 离座提醒开始（away_since = base+12）
    assert s.state == State.AWAY

    s.tick(gone, now=base + 43)             # 离座已 31 秒 → 自动休息
    assert s.state == State.RESTING


def test_sedentary_reminder():
    """连续坐满一小时应提醒活动，但不强行休息。"""
    s = PostureSession()
    to_monitoring(s)

    # 直接给一个大跨度，跳过等待
    s.sit_seconds = config.SEDENTARY_SECONDS - 0.5
    s.tick(good_metrics(), now=10_000.0)

    events = s.pop_events()
    assert any(e["level"] == "gentle" for e in events)
    assert s.state == State.MONITORING, "久坐提醒不应强行进入休息"


def test_resume_restarts_flow():
    """休息后点继续监督，应回到调整阶段并重新计时。"""
    s = PostureSession()
    base = to_monitoring(s)
    s.monitor_seconds = 600.0

    s.rest(now=base + 1)
    assert s.state == State.RESTING

    s.resume(now=base + 100)
    assert s.state == State.ADJUSTING
    assert s._round == 0
    # 休息不算会话结束：累计监督时长保留（只有退出才清零）
    assert s.monitor_seconds == 600.0


def test_rest_keeps_stats():
    """点"休息一下"再继续，累计坐正、最长连续、提醒次数都不应被重置。"""
    s = PostureSession()
    base = to_monitoring(s)
    s.good_seconds = 120.0
    s.best_streak = 90.0
    s.alert_count = 3

    s.rest(now=base + 1)
    assert s.state == State.RESTING
    s.resume(now=base + 60)          # 继续监督（会重新校准）

    assert s.good_seconds == 120.0
    assert s.best_streak == 90.0
    assert s.alert_count == 3
    assert s._streak == 0.0          # 连续被打断，当前这段归零
    assert s.sit_seconds == 0.0      # 久坐计时重新开始


def test_exit_from_any_state():
    """任意状态点退出，都应进入告别页并给出告别语。"""
    s = PostureSession()
    to_monitoring(s)
    s.good_seconds = 50.0
    s.alert_count = 2
    s.exit(now=100.0)

    assert s.state == State.FAREWELL
    assert s.good_seconds == 0.0 and s.alert_count == 0   # 退出清空累计统计
    events = s.pop_events()
    farewell = [e for e in events if e["level"] == "farewell"]
    assert farewell and "下次见" in farewell[0]["message"]


def test_lean_uses_relative_baseline():
    """监督中肩线倾角偏离自己基线超过阈值，应触发轻提示（即使绝对值不大）。

    这覆盖"正负不对称"的人：基线不是 0 时，用相对偏差才不会一边误报一边漏报。
    """
    s = PostureSession()
    base = to_monitoring(s)                      # 基线 shoulder_roll = 0.0
    # 髋被挡（降级路径），肩线从 0 偏到 +4.0，相对偏差 4.0 > 3.5
    leaned = good_metrics(torso_roll=None, shoulder_roll=4.0, shoulder_mid_x=0.5)

    t = base
    alerts = []
    for _ in range(12):                          # 6 秒 > 4 秒确认
        t += 0.5
        s.tick(leaned, now=t)
        alerts.extend(s.pop_events())

    nudges = [e for e in alerts if e["level"] == "nudge"]
    assert nudges, "肩线偏离基线应触发轻提示"
    assert nudges[0]["code"] == "lean"


def test_shift_side_triggers_nudge():
    """平移式侧弯（肩中点横向偏移，肩线本身不斜）应触发轻提示。

    这是旧算法的盲区：光测肩线倾角抓不到"整边肩膀移走"。
    """
    s = PostureSession()
    base = to_monitoring(s)                      # 基线 shoulder_mid_x = 0.5
    # 髋被挡（降级路径），肩线没斜(0°)，但中点横移 0.1 > 0.08
    shifted = good_metrics(torso_roll=None, shoulder_roll=0.0, shoulder_mid_x=0.6)

    t = base
    alerts = []
    for _ in range(12):                          # 6 秒 > 4 秒确认
        t += 0.5
        s.tick(shifted, now=t)
        alerts.extend(s.pop_events())

    nudges = [e for e in alerts if e["level"] == "nudge"]
    assert nudges, "平移侧弯应触发轻提示"
    assert nudges[0]["code"] == "shift"


def test_good_stats_accumulate():
    """持续坐正时，累计坐正时长和最长连续时长应随之增长。"""
    s = PostureSession()
    base = to_monitoring(s)

    t = base
    for _ in range(20):                          # 10 秒一直坐正
        t += 0.5
        s.tick(good_metrics(), now=t)
        s.pop_events()

    snap = s.snapshot(now=t, metrics=good_metrics())
    assert snap["good_seconds"] >= 9, snap["good_seconds"]
    assert snap["best_streak"] >= 9, snap["best_streak"]


def test_alert_count_increments():
    """产生提醒后，统计里的提醒次数应增加。"""
    s = PostureSession()
    base = to_monitoring(s)
    leaned = good_metrics(torso_roll=None, shoulder_roll=4.0)

    t = base
    for _ in range(12):                          # 6 秒，足以触发一次轻提示
        t += 0.5
        s.tick(leaned, now=t)
        s.pop_events()

    snap = s.snapshot(now=t, metrics=good_metrics())
    assert snap["alert_count"] >= 1, snap["alert_count"]


def main():
    tests = [
        test_happy_path_reaches_monitoring,
        test_bad_posture_goes_to_feedback,
        test_second_adjust_is_three_seconds,
        test_violation_needs_four_seconds,
        test_brief_absence_ignored,
        test_long_absence_enters_away,
        test_away_returns_keeps_stats,
        test_away_auto_rest_after_30s,
        test_sedentary_reminder,
        test_resume_restarts_flow,
        test_rest_keeps_stats,
        test_exit_from_any_state,
        test_lean_uses_relative_baseline,
        test_shift_side_triggers_nudge,
        test_good_stats_accumulate,
        test_alert_count_increments,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\n全部 {len(tests)} 个测试通过")


if __name__ == "__main__":
    main()
