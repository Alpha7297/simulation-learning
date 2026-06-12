## 1.requirements:

python==3.11.15

taichi==1.7.4

numpy

配置好环境请运行check_version.py

不需要其他库

**重要：修改参数后删除pycache**

**建议ti.arch使用cpu，这个问题中长方体数量较小，无法使用cuda并行优势，此时cpu由于数据传输更快反而更方便**

**taichi运行开始会编译一段时间，请勿在加载期间关闭窗口**

## 2.交互方法

使用wasd和鼠标右键移动相机

按下左键调整重力方向

## 3.项目位置

demo文件夹为几个展示的项目

constraint文件夹为求解绳子和铰接约束展示

videos文件夹为展示的视频

tasks文件夹为要求的几个任务