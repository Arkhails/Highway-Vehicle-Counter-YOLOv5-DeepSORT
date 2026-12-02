# Highway-Vehicle-Tracker
YOLOv5 + DeepSORT 高速目标（车辆、行人）时序计数监测系统

## 项目简介
本项目基于YOLOv5目标检测与DeepSORT跟踪算法，实现视频内车辆、行人的检测、持续跟踪与流量统计。
Python开发，配套Tkinter简易交互界面，适合本科计算机/遥感方向课程设计、毕设演示项目。
> 项目说明：本项目为课程实践项目，在已有开源算法基础上整合、封装、搭建交互界面。

## 技术栈
- Python3
- YOLOv5（目标检测）
- DeepSORT（多目标跟踪）
- Tkinter（图形界面）
- OpenCV

## 环境依赖
opencv-python
torch
torchvision
numpy
pyyaml


## 运行步骤
1. 本地新建 `weights` 文件夹
2. 自行下载预训练权重，放入weights：
   - yolov5m.pt（YOLOv5检测权重）
   - osnet_ibn_x1_0_MSMT17.pth（DeepSORT重识别权重）
3. 安装依赖
```bash
pip install -r requirements.txt

## 运行步骤
1. 本地新建 `weights` 文件夹
2. 自行下载预训练权重，放入weights：
   - yolov5m.pt（YOLOv5检测权重）
   - osnet_ibn_x1_0_MSMT17.pth（DeepSORT重识别权重）
3. 安装依赖
```bash
pip install -r requirements.txt
4. 运行程序：python src/main.py
