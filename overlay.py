# -*- coding: utf-8 -*-
"""桌面置顶悬浮提示窗（tkinter）。

为什么需要它：
浏览器标签一旦被切走，前端定时轮询会被浏览器节流
（切走 5 分钟后降到约 1 分钟一次），坐姿提示会延迟甚至看不到。
这个窗口由 Python 直接驱动、始终置顶，切到任何软件都能立刻看到具体提示。

设计要点：
- tkinter 只能在主线程创建和运行，所以 app.py 把主线程让给它，
  Flask 挪到后台线程。
- 后台线程不能直接改界面，只能往队列里塞消息；
  主线程用 after() 定时取队列刷新——这是 tkinter 的标准线程安全做法。
"""
import queue
import tkinter as tk

# 各类提示的背景色：偏深、不刺眼，避免打断工作
LEVEL_COLORS = {
    "praise": "#1f7a4d",    # 表扬
    "suggest": "#8a5a1c",   # 建议
    "nudge": "#8a2a2a",     # 轻提示（最需要注意）
    "gentle": "#8a5a1c",    # 温和提醒
    "farewell": "#3a3a3a",  # 告别
}

IDLE_BG = "#2b2f36"                 # 无提示时的深灰
IDLE_TEXT = "坐姿小助手 · 守护中"
SHOW_SECONDS = 6000                 # 一条提示显示多久（毫秒）
POLL_MS = 120                       # 队列轮询间隔（毫秒）


class Overlay:
    """一个无边框、半透明、始终置顶的小窗口。"""

    def __init__(self, width=330, height=80):
        self.q = queue.Queue()
        self.width = width
        self.height = height
        self._reset_job = None
        self._drag_x = 0
        self._drag_y = 0

        self.root = tk.Tk()
        self.root.overrideredirect(True)         # 去掉标题栏
        self.root.attributes("-topmost", True)   # 始终置顶
        self.root.attributes("-alpha", 0.93)     # 略微透明

        # 默认放在屏幕右下角（任务栏上方一点）
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x = sw - self.width - 24
        y = sh - self.height - 90
        self.root.geometry("%dx%d+%d+%d" % (self.width, self.height, x, y))

        self.frame = tk.Frame(self.root, bg=IDLE_BG)
        self.frame.pack(fill="both", expand=True)

        # 第一行：小字说明 + 关闭按钮
        self.title = tk.Label(
            self.frame, text="坐姿小助手", fg="#9aa4b2", bg=IDLE_BG,
            font=("Microsoft YaHei", 9), anchor="w",
        )
        self.title.place(x=14, y=8)

        self.close = tk.Label(
            self.frame, text="×", fg="#9aa4b2", bg=IDLE_BG,
            font=("Microsoft YaHei", 12), cursor="hand2",
        )
        self.close.place(relx=1.0, x=-12, y=4, anchor="ne")

        # 第二行：提示大字
        self.msg = tk.Label(
            self.frame, text=IDLE_TEXT, fg="#ffffff", bg=IDLE_BG,
            font=("Microsoft YaHei", 12, "bold"), anchor="w",
        )
        self.msg.place(x=14, y=34)

        # 按住任意位置可拖动窗口
        for widget in (self.frame, self.title, self.msg):
            widget.bind("<Button-1>", self._on_press)
            widget.bind("<B1-Motion>", self._on_drag)

        # 点 × 关闭：关掉悬浮窗等于退出整个程序
        self.close.bind("<Button-1>", lambda e: self.root.destroy())

    # ---------- 对外接口：后台线程调用，只入队，绝不碰界面 ----------
    def push(self, level, message):
        """线程安全：把提示放进队列，由主线程取出显示。"""
        self.q.put((level, message))

    # ---------- 主线程内部逻辑 ----------
    def _on_press(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag(self, event):
        x = self.root.winfo_x() + event.x - self._drag_x
        y = self.root.winfo_y() + event.y - self._drag_y
        self.root.geometry("+%d+%d" % (x, y))

    def _poll(self):
        """主线程定时消费队列（tkinter 不允许跨线程直接改界面）。"""
        try:
            while True:
                level, message = self.q.get_nowait()
                self._show(level, message)
        except queue.Empty:
            pass
        self.root.after(POLL_MS, self._poll)

    def _paint(self, bg, text):
        """统一切换背景色与文字，避免只改一半导致残影。"""
        self.frame.configure(bg=bg)
        self.title.configure(bg=bg)
        self.close.configure(bg=bg)
        self.msg.configure(bg=bg, text=text, fg="#ffffff")

    def _show(self, level, message):
        self._paint(LEVEL_COLORS.get(level, IDLE_BG), message)
        if self._reset_job is not None:
            self.root.after_cancel(self._reset_job)
        self._reset_job = self.root.after(SHOW_SECONDS, self._reset)

    def _reset(self):
        self._reset_job = None
        self._paint(IDLE_BG, IDLE_TEXT)

    def run(self):
        self.root.after(POLL_MS, self._poll)
        self.root.mainloop()
