标注 & 训练一体化解决方案 | 深度学习AI平台｜自研
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/860613a50d5d4567a2e8ddbff38e86e9.png)

【核心功能】
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f4cabb4520a74666869c2093b7ab546f.png)

1、训练任务：支持目标检测、语义分割、图像分类、旋转目标、实例分割五类任务
2、可视化训练![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0d0f9b63023f4350a03bd7094d9ef00a.png)

* 一键开启模型训练
* 实时查看训练进度和效果
* 过漏检数据自动保存
* 实时查看模型在测试图像上的可视化渲染效果
* 全流程本地化操作，无需联网，数据安全！![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3e5a45cb45af408a853ac1357ea0512a.png)

3、可视化测试：可直接在本地图像上查看检测识别效果
4、显卡加速：自动识别本机显卡，支持 NVIDIA GPU 加速，高效处理大规模数据。100张图，1张4060显卡，图像分类训练时长36秒，语义分割90秒，实例分割75秒![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/03e0426c46f94a3e9ba1919befc34242.png)

5、AI平台标注软件：基于本人多年实战经验改进、重构labelme，同事离职都要copy带走的软件！![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/66c281652861471a96b723a7fce28ff1.png)

6、一键安装AI平台：无需自己动手配置环境+改环境变量+安装anaconda、pip、cuda、pytorch等繁杂操作！一键安装全部搞定！![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4294b1a16b52479096a202dc6f859c7b.png)



【一站式AI训练平台，让深度学习更简单！】
# 深度学习AI训练平台（标注&训练一体化）完整方案
以下简介作为参考学习使用

---

## 一、平台核心功能说明表
| 功能模块 | 详细说明 | 核心优势 |
| :--- | :--- | :--- |
| **多任务训练支持** | 目标检测 / 语义分割 / 图像分类 / 旋转目标 / 实例分割 5类任务 | 工业、农业、医疗等多场景通用 |
| **可视化训练** | 一键启动训练，实时显示进度条、损失曲线、mAP曲线 | 训练过程直观可控，早停、调参更高效 |
| **自动数据收集** | 自动保存过漏检/难样本/标注错误数据 | 迭代优化效率翻倍，快速定位模型短板 |
| **实时测试渲染** | 训练中/训练后可直接在测试图上查看检测效果 | 所见即所得，快速验证模型效果 |
| **本地数据安全** | 全流程离线运行，无需联网 | 数据不出本地，满足工业/涉密项目要求 |
| **GPU加速训练** | 自动识别NVIDIA显卡，支持CUDA加速 | 100张图（4060）：分类36s / 分割90s / 实例分割75s |
| **增强版标注工具** | 重构Labelme，支持AI辅助标注、快捷键优化 | 标注效率提升10倍，同事离职都要拷贝 |
| **一键安装部署** | 免环境配置，无需安装Anaconda/PyTorch/CUDA | 新手也能直接用，开箱即用 |

---

## 二、平台架构总览
```
AI_Training_Platform/
├── LabelTool/         # 增强版标注工具（重构Labelme）
├── TrainCore/         # 训练引擎（YOLO/分割/分类）
├── TestViewer/        # 可视化测试模块
├── GUI/               # 主界面
└── run.bat            # 一键启动脚本
```

---

## 三、核心代码框架（Python+PyQt）

### 1. 主界面 `main.py`
```python
import sys
from PyQt5.QtWidgets import *
from GUI.label_window import LabelWindow
from GUI.train_window import TrainWindow
from GUI.test_window import TestWindow

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI训练平台 - 标注&训练一体化")
        self.setFixedSize(1200, 800)
        self.init_ui()

    def init_ui(self):
        tab_widget = QTabWidget()
        tab_widget.addTab(LabelWindow(), "数据标注")
        tab_widget.addTab(TrainWindow(), "模型训练")
        tab_widget.addTab(TestWindow(), "模型测试")
        self.setCentralWidget(tab_widget)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
```

---

### 2. 训练模块 `train_core.py`（以目标检测为例）
```python
from ultralytics import YOLO
import torch
import threading

class TrainEngine:
    def __init__(self, task_type="detect"):
        self.task_type = task_type
        self.model = None
        self.running = False

    def load_model(self, model_name="yolov8s.pt"):
        self.model = YOLO(model_name)

    def start_train(self, data_yaml, epochs=100, batch=16):
        if not self.model:
            raise ValueError("请先加载模型")
        self.running = True
        def train_thread():
            self.model.train(
                data=data_yaml,
                epochs=epochs,
                batch=batch,
                device=0 if torch.cuda.is_available() else "cpu",
                callbacks=[self.on_epoch_end]
            )
            self.running = False
        threading.Thread(target=train_thread).start()

    def on_epoch_end(self, trainer):
        # 更新UI曲线、进度条
        pass
```

---

### 3. 增强版标注工具 `label_tool.py`（简化）
```python
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from utils.sam_predictor import SamPredictor

class LabelWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.sam = SamPredictor("efficient_sam.pt")
        self.init_ui()

    def init_ui(self):
        layout = QHBoxLayout(self)
        self.img_label = QLabel()
        self.control_panel = QWidget()
        # 标注、AI辅助、保存等按钮
        layout.addWidget(self.img_label, stretch=3)
        layout.addWidget(self.control_panel, stretch=1)

    def on_image_click(self, event):
        # AI辅助标注：点击生成掩码
        pass
```

---

### 4. 可视化测试模块 `test_viewer.py`
```python
from ultralytics import YOLO
import cv2
from PyQt5.QtWidgets import *

class TestWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.model = None
        self.init_ui()

    def load_model(self, model_path):
        self.model = YOLO(model_path)

    def predict_image(self, img_path):
        img = cv2.imread(img_path)
        results = self.model(img, conf=0.5)
        annotated = results[0].plot()
        # 显示在UI上
        pass
```

---

## 四、一键安装与部署说明
1. **依赖清单**
```txt
PyQt5
ultralytics
opencv-python
torch
torchvision
```

2. **一键打包（生成免环境exe）**
```bash
pyinstaller --onefile --windowed --add-data "models;models" main.py
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/43f71eeb086948bcb8249e1eeccffb82.png)


---

以上文字及代码仅供参考学习使用。
