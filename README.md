# 坐姿小助手（Posture Guard）

基于 MediaPipe 与 Python 的坐姿监督应用。使用普通摄像头实时检测低头、身体歪斜、平移侧弯与用眼距离过近，并通过网页界面、温和提示音和桌面置顶悬浮窗提醒用户改善坐姿。

> 南开大学 Python 综合课程设计 · 应用型项目 · 个人独立完成

## 功能

- **实时坐姿检测**：头部过低、身体歪斜、肩膀一高一低
- **平移侧弯检测**：上半身整体向一侧横向偏移
- **用眼距离检测**：离屏幕或桌面太近
- **个人基线校准**：只和"你自己坐正时的状态"比较，适应个体差异
- **久坐提醒**：连续坐满 1 小时提醒起身活动
- **离座处理**：离开 10 秒提醒、30 秒自动休息，返回后继续累计
- **数据统计**：累计坐正时长、最长连续坐正、提醒次数
- **桌面悬浮提醒**：置顶小窗，切换到其他软件时仍可见
- 三套主题、提示音、白噪音与背景音乐

## 快速开始

### 1. 安装依赖

```
pip install -r requirements.txt
```

要求 Python 3.10 及以上（开发环境为 3.14）。

### 2. 准备模型

`models/` 目录下需要两个模型文件：

- `face_landmarker.task`
- `pose_landmarker_lite.task`

若缺失，执行：

```
python tools/download_model.py
```

### 3. 启动

方式一（推荐）：双击 `启动坐姿小助手.bat`

方式二：命令行

```
python app.py
```

然后在浏览器访问 http://127.0.0.1:5000

启动后屏幕右下角会出现一个置顶悬浮窗，可拖动，点 `×` 关闭。

## 使用流程

1. 打开页面，阅读三步引导
2. 点击「开始使用」，保持坐正 5 秒完成个人基线校准
3. 进入监督状态，系统开始实时检测
4. 出现不良姿势时，会有文字提示、提示音与悬浮窗提醒

## 目录结构

```
posture_guard/
├── app.py                 # 程序入口：Flask 服务 + 摄像头线程 + 桌面悬浮窗
├── config.py              # 所有可调参数（判定阈值、时长）
├── core/
│   ├── landmarks.py       # MediaPipe 人脸 / 人体关键点检测封装
│   ├── metrics.py         # 单帧指标计算
│   ├── posture.py         # 肩线、躯干角度等几何计算
│   ├── filters.py         # 指数平滑，抗画面抖动
│   └── session.py         # 状态机（校准 / 监督 / 休息 / 离座）
├── web/templates/
│   └── index.html         # 前端页面（HTML + CSS + JS 单文件）
├── tools/
│   ├── preview.py         # 实时指标调试工具
│   └── download_model.py  # 模型下载脚本
├── tests/
│   ├── test_session.py    # 状态机测试（16 个）
│   └── test_geometry.py   # 几何计算测试（5 个）
├── models/                # MediaPipe 模型文件
├── requirements.txt
└── 启动坐姿小助手.bat
```

## 技术栈

| 层次 | 技术 |
| --- | --- |
| 编程语言 | Python 3.14 |
| 视觉检测 | MediaPipe Tasks API、OpenCV |
| 数值计算 | NumPy |
| Web 后端 | Flask |
| 前端 | 原生 HTML / CSS / JavaScript |
| 音频 | Web Audio API |
| 桌面悬浮窗 | tkinter |

## 测试

```
python tests/test_session.py
python tests/test_geometry.py
```

共 21 个测试用例，全部通过。

## 说明

- 距离判断依赖摄像头位于使用者正前方，笔记本内置摄像头效果最佳
- 本程序仅用于姿势提醒，不用于医学诊断
- 头部检测依赖面部关键点质量，头发大面积遮挡脸颊时识别效果会下降
