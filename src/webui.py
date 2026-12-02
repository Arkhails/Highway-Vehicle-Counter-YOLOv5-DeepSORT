# 设置环境变量，限制线程数为1，因Python GIL特性控制并行线程
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import copy
import sys

sys.path.insert(0, './yolov5')

import argparse
import os
import platform
import shutil
import time
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.backends.cudnn as cudnn

from yolov5.models.experimental import attempt_load
from yolov5.utils.downloads import attempt_download
from yolov5.models.common import DetectMultiBackend
from yolov5.utils.datasets import LoadImages, LoadStreams, VID_FORMATS
from yolov5.utils.general import (LOGGER, check_img_size, non_max_suppression, scale_coords,
                                  check_imshow, xyxy2xywh, increment_path, strip_optimizer, colorstr)
from yolov5.utils.torch_utils import select_device, time_sync
from yolov5.utils.plots import Annotator, colors, save_one_box
from tracker.utils.parser import get_config
from tracker.deep_sort import DeepSort

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # yolov5-deepsort根目录
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))

# 全局计数变量，分别记录行人和公交车
person_count = 0
bus_count = 0
tracked_ids = set()  # 用于记录已追踪计数的目标ID


def detect(opt, grstatus=False):
    global person_count, bus_count, tracked_ids
    out, source, yolo_model, deep_sort_model, show_vid, save_vid, save_txt, imgsz, evaluate, half, \
        project, exist_ok, update, save_crop = opt.output, opt.source, opt.yolo_model, opt.deep_sort_model, opt.show_vid, opt.save_vid, \
        opt.save_txt, opt.imgsz, opt.evaluate, opt.half, opt.project, opt.exist_ok, opt.update, opt.save_crop
    webcam = source == '0' or source.startswith('rtsp') or source.startswith('http') or source.endswith('.txt')

    # 设备初始化，自动选择CPU/GPU
    device = select_device(opt.device)
    half &= (device.type != 'cpu')

    # 输出目录处理，存在则删除重建
    if not evaluate:
        if os.path.exists(out):
            shutil.rmtree(out)
        os.makedirs(out)

        # 构建输出目录路径
    if type(yolo_model) is str:
        exp_name = yolo_model.split(".")[0]
    elif type(yolo_model) is list and len(yolo_model) == 1:
        exp_name = yolo_model[0].split(".")[0]
    else:
        exp_name = "ensemble"
    exp_name += "_" + deep_sort_model.split('/')[-1].split('.')[0]
    save_dir = increment_path(Path(project) / exp_name, exist_ok=exist_ok)
    (save_dir / 'tracks' if save_txt else save_dir).mkdir(parents=True, exist_ok=True)

    # 加载YOLO模型
    model = DetectMultiBackend(yolo_model, device=device, dnn=opt.dnn)
    stride, names, pt = model.stride, model.names, model.pt
    imgsz = check_img_size(imgsz, s=stride)

    # 半精度模式设置
    if pt:
        model.model.half() if half else model.model.float()

        # 数据加载器配置
    vid_path, vid_writer = None, None
    if show_vid:
        show_vid = check_imshow()

        # 根据输入源初始化数据集加载器
    if webcam:
        show_vid = check_imshow()
        cudnn.benchmark = True
        dataset = LoadStreams(source, img_size=imgsz, stride=stride, auto=pt)
        nr_sources = len(dataset)
    else:
        dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=pt)
        nr_sources = 1
    vid_path, vid_writer, txt_path = [None] * nr_sources, [None] * nr_sources, [None] * nr_sources

    # 初始化DeepSORT追踪器
    cfg = get_config()
    cfg.merge_from_file(opt.config_deepsort)
    deepsort_list = []
    for _ in range(nr_sources):
        deepsort_list.append(
            DeepSort(
                deep_sort_model,
                device,
                max_dist=cfg.DEEPSORT.MAX_DIST,
                max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
                max_age=cfg.DEEPSORT.MAX_AGE,
                n_init=cfg.DEEPSORT.N_INIT,
                nn_budget=cfg.DEEPSORT.NN_BUDGET,
            )
        )
    outputs = [None] * nr_sources

    # 获取类别名称映射
    names = model.module.names if hasattr(model, 'module') else model.names

    # 模型预热，提升推理速度
    model.warmup(imgsz=(1 if pt else nr_sources, 3, *imgsz))
    dt, seen = [0.0, 0.0, 0.0, 0.0], 0

    # 逐帧处理视频/图像数据
    for frame_idx, (path, im, im0s, vid_cap, s) in enumerate(dataset):
        t1 = time_sync()
        im = torch.from_numpy(im).to(device)
        im = im.half() if half else im.float()
        im /= 255.0
        if len(im.shape) == 3:
            im = im[None]
        t2 = time_sync()
        dt[0] += t2 - t1

        # 模型推理预测
        visualize = increment_path(save_dir / Path(path[0]).stem, mkdir=True) if opt.visualize else False
        pred = model(im, augment=opt.augment, visualize=visualize)
        t3 = time_sync()
        dt[1] += t3 - t2

        # NMS非极大值抑制，过滤重复框
        pred = non_max_suppression(pred, opt.conf_thres, opt.iou_thres, opt.classes, opt.agnostic_nms,
                                   max_det=opt.max_det)
        dt[2] += time_sync() - t3

        # 逐路（摄像头/视频流）处理检测结果
        for i, det in enumerate(pred):
            seen += 1
            # 路径与文件名处理
            if webcam:
                p, im0, _ = path[i], im0s[i].copy(), dataset.count
                p = Path(p)
                s += f'{i}: '
                txt_file_name = p.name
                save_path = str(save_dir / p.name)
            else:
                p, im0, _ = path, im0s.copy(), getattr(dataset, 'frame', 0)
                p = Path(p)
                if source.endswith(VID_FORMATS):
                    txt_file_name = p.stem
                    save_path = str(save_dir / p.name)
                else:
                    txt_file_name = p.parent.name
                    save_path = str(save_dir / p.parent.name)

            txt_path = str(save_dir / 'tracks' / txt_file_name)
            s += '%gx%g ' % im.shape[2:]
            imc = im0.copy() if save_crop else im0
            imo = copy.deepcopy(im0)
            annotator = Annotator(im0, line_width=2, pil=not ascii)

            w, h = im0.shape[1], im0.shape[0]

            if det is not None and len(det):
                # 缩放检测框坐标到原图尺寸
                det[:, :4] = scale_coords(im.shape[2:], det[:, :4], im0.shape).round()

                # 统计每类目标数量并拼接显示字符串
                for c in det[:, -1].unique():
                    n = (det[:, -1] == c).sum()
                    s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "

                    # 格式转换，准备输入DeepSORT
                xywhs = xyxy2xywh(det[:, 0:4])
                confs = det[:, 4]
                clss = det[:, 5]

                # DeepSORT追踪
                t4 = time_sync()
                outputs[i] = deepsort_list[i].update(xywhs.cpu(), confs.cpu(), clss.cpu(), im0)
                t5 = time_sync()
                dt[3] += t5 - t4

                # 处理追踪结果，执行计数逻辑
                if len(outputs[i]) > 0:
                    for j, (output, conf) in enumerate(zip(outputs[i], confs)):
                        bboxes = output[0:4]
                        obj_id = output[4]
                        obj_cls = output[5]
                        # 执行计数逻辑（按person和bus类别区分）
                        count_objects(bboxes, w, h, obj_id, obj_cls)

                        # 保存追踪结果到txt文件（MOT格式）
                        if save_txt:
                            bbox_left, bbox_top, bbox_w, bbox_h = bboxes[0], bboxes[1], bboxes[2] - bboxes[0], bboxes[
                                3] - bboxes[1]
                            with open(txt_path + '.txt', 'a') as f:
                                f.write(('%g ' * 10 + '\n') % (frame_idx + 1, obj_id, bbox_left,
                                                               bbox_top, bbox_w, bbox_h, -1, -1, -1, i))

                        # 绘制检测框与标签到图像
                        if save_vid or save_crop or show_vid:
                            c = int(obj_cls)
                            label = f'{obj_id} {names[c]} {conf:.2f}'
                            annotator.box_label(bboxes, label, color=colors(c, True))
                            # 保存裁剪的目标区域
                            if save_crop:
                                txt_file_name = txt_file_name if (isinstance(path, list) and len(path) > 1) else ''
                                save_one_box(bboxes, imc, file=save_dir / 'crops' / txt_file_name / names[
                                    c] / f'{obj_id}' / f'{p.stem}.jpg', BGR=True)

                LOGGER.info(f'{s}Done. YOLO:({t3 - t2:.3f}s), DeepSort:({t5 - t4:.3f}s)')

            else:
                # 无检测结果时，推进追踪器状态
                deepsort_list[i].increment_ages()
                LOGGER.info('No detections')

            # 可视化处理：绘制计数、显示图像
            im0 = annotator.result()
            if show_vid:
                # 绘制计数信息，显示Person和Bus
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 2.5  # 字体大小
                thickness = 4  # 字体粗细

                # 显示Person计数，颜色为绿色 (BGR格式)
                cv2.putText(im0, f"Person: {person_count}", (50, 100),
                            font, font_scale, (0, 255, 0), thickness, cv2.LINE_AA)

                # 显示Bus计数，颜色为蓝色，位置在Person计数下方
                cv2.putText(im0, f"Bus: {bus_count}", (50, 170),
                            font, font_scale, (255, 0, 0), thickness, cv2.LINE_AA)

                # Gradio可视化模式下，返回图像供前端展示
                if grstatus:
                    yield cv2.cvtColor(imo, cv2.COLOR_BGR2RGB), cv2.cvtColor(im0, cv2.COLOR_BGR2RGB)
                # 普通窗口显示，控制窗口大小（通过缩放图像实现）
                scaled_im0 = cv2.resize(im0, (int(w * 0.6), int(h * 0.6)))  # 缩放到60%大小
                cv2.imshow(str(p), scaled_im0)
                cv2.waitKey(1)

                # 保存带检测结果的视频
            if save_vid:
                # 绘制计数信息到待保存帧
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 2.5
                thickness = 4
                cv2.putText(im0, f"Person: {person_count}", (50, 100),
                            font, font_scale, (0, 255, 0), thickness, cv2.LINE_AA)
                cv2.putText(im0, f"Bus: {bus_count}", (50, 170),
                            font, font_scale, (255, 0, 0), thickness, cv2.LINE_AA)

                # 初始化视频写入器
                if vid_path[i] != save_path:
                    vid_path[i] = save_path
                    if isinstance(vid_writer[i], cv2.VideoWriter):
                        vid_writer[i].release()
                    if vid_cap:
                        fps = vid_cap.get(cv2.CAP_PROP_FPS)
                        w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    else:
                        fps, w, h = 30, im0.shape[1], im0.shape[0]
                    save_path = str(Path(save_path).with_suffix('.mp4'))
                    vid_writer[i] = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                vid_writer[i].write(im0)

                # 输出性能统计信息
    t = tuple(x / seen * 1E3 for x in dt)
    LOGGER.info(f'Speed: %.1fms pre-process, %.1fms inference, %.1fms NMS, %.1fms deep sort update \
        per image at shape {(1, 3, *imgsz)}' % t)
    if save_txt or save_vid:
        s = f"\n{len(list(save_dir.glob('tracks/*.txt')))} tracks saved to {save_dir / 'tracks'}" if save_txt else ''
        LOGGER.info(f"Results saved to {colorstr('bold', save_dir)}{s}")
    if update:
        strip_optimizer(yolo_model)


def count_objects(box, w, h, obj_id, obj_cls):
    global person_count, bus_count, tracked_ids
    # 计算目标中心点坐标
    center_x = int(box[0] + (box[2] - box[0]) / 2)
    center_y = int(box[1] + (box[3] - box[1]) / 2)

    # 根据类别ID计数（YOLOv5默认类别中：0是person，5是bus）
    if obj_id not in tracked_ids:  # 避免重复计数
        if obj_cls == 0:  # 0对应person类别
            person_count += 1
            tracked_ids.add(obj_id)
        elif obj_cls == 5:  # 5对应bus类别
            bus_count += 1
            tracked_ids.add(obj_id)


if __name__ == '__main__':
    # 命令行参数解析
    parser = argparse.ArgumentParser()
    parser.add_argument('--yolo_model', nargs='+', type=str, default='yolov5m.pt', help='模型路径')
    parser.add_argument('--deep_sort_model', type=str, default='osnet_ibn_x1_0_MSMT17', help='DeepSORT模型路径')
    parser.add_argument('--source', type=str, default='example.mp4', help='输入源（视频/摄像头）')
    parser.add_argument('--output', type=str, default='inference/output', help='输出文件夹')
    parser.add_argument('--imgsz', '--img', '--img-size', nargs='+', type=int, default=[640], help='推理尺寸')
    parser.add_argument('--conf-thres', type=float, default=0.5, help='置信度阈值')
    parser.add_argument('--iou-thres', type=float, default=0.5, help='NMS交并比阈值')
    parser.add_argument('--fourcc', type=str, default='mp4v', help='视频编码格式')
    parser.add_argument('--device', default='', help='设备（cuda:0/cpu）')
    parser.add_argument('--show-vid', action='store_true', help='显示视频结果', default=True)
    parser.add_argument('--save-vid', action='store_true', help='保存视频结果')
    parser.add_argument('--save-txt', action='store_true', help='保存跟踪结果到txt文件')
    # class 0 is person, 1 is bicycle, 2 is car... 79 is oven
    parser.add_argument('--classes', nargs='+', type=int, help='按类别过滤: --class 0, 或 --class 16 17')
    parser.add_argument('--agnostic-nms', action='store_true', help='类别无关的NMS')
    parser.add_argument('--augment', action='store_true', help='增强推理')
    parser.add_argument('--update', action='store_true', help='更新所有模型')
    parser.add_argument('--evaluate', action='store_true', help='评估模式')
    parser.add_argument("--config_deepsort", type=str, default="tracker/configs/deep_sort.yaml")
    parser.add_argument("--half", action="store_true", help="使用FP16半精度推理")
    parser.add_argument('--visualize', action='store_true', help='可视化特征')
    parser.add_argument('--max-det', type=int, default=1000, help='每张图像的最大检测数')
    parser.add_argument('--save-crop', action='store_true', help='保存裁剪的预测框')
    parser.add_argument('--dnn', action='store_true', help='使用OpenCV DNN进行ONNX推理')
    parser.add_argument('--project', default=ROOT / 'runs/track', help='保存结果到project/name')
    parser.add_argument('--name', default='exp', help='保存结果到project/name')
    parser.add_argument('--exist-ok', action='store_true', help='现有project/name可以使用，不增加编号')
    opt = parser.parse_args()
    opt.imgsz *= 2 if len(opt.imgsz) == 1 else 1  # expand

    # 选择运行模式
    origin = False  # 切换是否使用Gradio界面
    if origin:
        # 原始命令行模式
        with torch.no_grad():
            detect(opt)
    else:
        # 使用Gradio创建交互式界面
        import gradio as gr


        def mydetect(videoname):
            """Gradio接口函数，处理视频并返回帧"""
            opt.source = videoname
            with torch.no_grad():
                for x in detect(opt, grstatus=True):
                    yield x[0], x[1]  # 返回原始帧和处理后的帧


        # 创建Gradio演示
        demo = gr.Interface(
            fn=mydetect,
            inputs=gr.Video(sources="upload"),
            outputs=[gr.Image(label="原始视频"), gr.Image(label="处理结果")],
            title="人员与公交车追踪计数系统",
            description="上传视频，系统将实时检测和追踪人员与公交车，并显示计数结果"
        )

        # 启动Gradio应用
        demo.queue().launch(share=False)