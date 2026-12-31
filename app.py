"""坐姿监督程序 —— Web 后端入口。

整体结构（重要，理解了就懂 Flask 了）：

    后台线程 Worker         Flask 路由
    ┌──────────────┐       ┌────────────────┐
    │ 读摄像头      │       │ GET  /          │ 返回网页
    │ 跑 MediaPipe  │ ───▶  │ GET  /video_feed│ 推视频流
    │ 更新 session  │ 共享  │ GET  /api/status│ 返回状态和提示
    │ 存下最新画面  │ 状态  │ POST /api/xxx   │ 按钮动作
    └──────────────┘       └────────────────┘

为什么要有后台线程？
    如果摄像头处理放在路由里，每请求一次就重新开一次摄像头，必卡死。
    所以让一个线程一直跑，把"最新一帧"存起来，路由只负责取。

启动：
    cd posture_guard
    python app.py
然后浏览器打开 http://127.0.0.1:5000
"""

import threading
import time

import cv2
from flask import Flask, Response, jsonify, render_template

import config
from core import metrics, posture
from core.filters import MetricsSmoother
from core.landmarks import FaceAnalyzer, PoseAnalyzer
from core.session import PostureSession

app = Flask(__name__, template_folder="web/templates", static_folder="web/static")

# 后台线程和路由之间共享的数据，用锁保护，避免读到半截
_lock = threading.Lock()
_shared = {"frame": None, "metrics": None}


def draw_overlay(frame, face, pose, data, session=None):
    """在画面上画关键点、身体中线，以及实时坐姿数值。

    让用户能亲眼看到系统"有没有在工作"：
      - 肩线 + 中点：正常绿色，肩线偏差或横向平移超阈值时变红
      - 橙色竖虚线：标记"坐正时肩中点的基线位置"
        平移侧弯时，绿色中点会明显偏离这条虚线——平移就这样被"看见"了
      - 左上角数值：实时显示 dev（肩线偏差）和 shift（横向平移）及对应阈值
    """
    h, w = frame.shape[:2]

    # 基线只有在"坐正通过评估、进入监督"后才建立；之前为 None
    base_roll = getattr(session, "baseline_shoulder_roll", None) if session else None
    base_x = getattr(session, "baseline_shoulder_x", None) if session else None

    if face is not None:
        for idx in (metrics.LEFT_CHEEK, metrics.RIGHT_CHEEK,
                    metrics.NOSE_TIP, metrics.CHIN):
            lm = face.landmarks[idx]
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (0, 220, 120), -1)

    bad = False            # 是否有肩部违规（决定肩线变红还是绿）
    dev_text = shift_text = "--"

    if pose is not None:
        ls, rs = pose[posture.LEFT_SHOULDER], pose[posture.RIGHT_SHOULDER]
        if (ls.visibility >= config.MIN_VISIBILITY
                and rs.visibility >= config.MIN_VISIBILITY):
            p1 = (int(ls.x * w), int(ls.y * h))
            p2 = (int(rs.x * w), int(rs.y * h))
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)

            # 相对自己基线的偏差——监督阶段真正用来判定的量
            roll = data.get("shoulder_roll")
            mid_x = data.get("shoulder_mid_x")
            dev = (roll - base_roll) if (roll is not None and base_roll is not None) else None
            shift = (mid_x - base_x) if (mid_x is not None and base_x is not None) else None

            if dev is not None:
                dev_text = f"{dev:+.1f}°"
                if abs(dev) > config.SHOULDER_TILT_DELTA:
                    bad = True
            if shift is not None:
                shift_text = f"{shift:+.3f}"
                if abs(shift) > config.SHOULDER_SHIFT_LIMIT:
                    bad = True

            line_color = (0, 0, 255) if bad else (0, 220, 120)   # 红=违规，绿=正常
            cv2.line(frame, p1, p2, line_color, 3)               # 肩线
            cv2.line(frame, mid, (mid[0], min(mid[1] + 180, h - 2)),
                     line_color, 2)                               # 竖直参考线
            cv2.circle(frame, mid, 6, line_color, -1)

            # 基线位置：橙色竖虚线，横向平移时绿点会偏离它
            if base_x is not None:
                bx = int(base_x * w)
                cv2.line(frame, (bx, 0), (bx, h), (0, 200, 255), 1, cv2.LINE_AA)

    # 左上角数值面板
    tip = "（坐正通过评估后建立基线）" if base_roll is None else ""
    cv2.putText(frame, f"dev 肩偏: {dev_text}  阈值{config.SHOULDER_TILT_DELTA:.1f}",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"shift平移: {shift_text}  阈值{config.SHOULDER_SHIFT_LIMIT:.2f}{tip}",
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    return frame


class Worker(threading.Thread):
    """后台线程：持续处理摄像头，更新会话状态。"""

    def __init__(self):
        super().__init__(daemon=True)
        self.session = PostureSession()
        self.smoother = MetricsSmoother()
        self.error = None

    def run(self):
        cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.error = "打不开摄像头，请检查是否被其他程序占用"
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

        try:
            with FaceAnalyzer() as face_analyzer, PoseAnalyzer() as pose_analyzer:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        time.sleep(0.05)
                        continue

                    frame = cv2.flip(frame, 1)   # 镜像，符合照镜子的直觉

                    face = face_analyzer.detect(frame)
                    pose = pose_analyzer.detect(frame)
                    data = metrics.extract(face, pose, frame)
                    data = self.smoother.apply(data)

                    # 每帧都喂给状态机，它自己根据当前状态决定要不要处理
                    self.session.tick(data)

                    annotated = draw_overlay(frame, face, pose, data, self.session)
                    with _lock:
                        _shared["frame"] = annotated
                        _shared["metrics"] = data
        except Exception as exc:      # 摄像头拔掉、模型缺失等
            self.error = str(exc)
        finally:
            cap.release()


worker = Worker()
worker.start()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """MJPEG 视频流。前端用一个 <img src="/video_feed"> 就能显示。"""

    def gen():
        while True:
            with _lock:
                frame = _shared["frame"]
            if frame is None:
                time.sleep(0.05)
                continue
            ok, buf = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buf.tobytes() + b"\r\n")
            time.sleep(1.0 / config.TARGET_FPS)

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    """前端每 0.5 秒调一次，拿到状态 + 本次要显示的提示。"""
    with _lock:
        data = _shared["metrics"]
    snap = worker.session.snapshot(metrics=data)
    snap["events"] = worker.session.pop_events()   # 取走即清空，不会重复提示
    snap["error"] = worker.error
    return jsonify(snap)


# ---------------- 按钮动作 ----------------
# 这四个都用 POST：它们会改变状态，不是单纯读取


@app.route("/api/start", methods=["POST"])
def api_start():
    worker.session.start()
    return jsonify({"ok": True})


@app.route("/api/adjusted", methods=["POST"])
def api_adjusted():
    worker.session.confirm_adjusted()
    return jsonify({"ok": True})


@app.route("/api/rest", methods=["POST"])
def api_rest():
    worker.session.rest()
    return jsonify({"ok": True})


@app.route("/api/resume", methods=["POST"])
def api_resume():
    worker.session.resume()
    return jsonify({"ok": True})


@app.route("/api/exit", methods=["POST"])
def api_exit():
    worker.session.exit()
    return jsonify({"ok": True})


def _serve():
    """启动 Flask 网页服务（供后台线程调用）。

    debug 设为 False：服务现在跑在子线程里，
    Werkzeug 的调试模式会在子线程注册信号处理器时报错。
    出错信息照样会打印到控制台，排查不受影响。
    """
    app.run(host=config.HOST, port=config.PORT,
            debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    # 桌面悬浮窗必须创建在主线程（tkinter 的硬性要求）。
    # 若当前环境没有图形界面，就自动退回"只开网页"的老方式，保证不影响可用性。
    overlay = None
    try:
        from overlay import Overlay
        overlay = Overlay()
        worker.session.add_listener(overlay.push)
    except Exception as exc:
        print("[提示] 桌面悬浮窗不可用，将只使用网页提示：", exc)

    if overlay is not None:
        # 主线程交给 tkinter 的消息循环，Flask 放到后台线程
        threading.Thread(target=_serve, daemon=True).start()
        overlay.run()          # 关掉悬浮窗即退出整个程序
    else:
        _serve()
