import sys
import torch
from PySide6.QtWidgets import QMainWindow,QApplication, QFileDialog
from PySide6.QtGui import  QPixmap,QImage
from mywindow3 import Ui_MainWindow   #放自己的界面窗口，这个地方放的是我自己的

def convert2QImage(img):
    height, width, channel = img.shape
    return QImage(img, width, height, width * channel, QImage.Format_RGB888)

class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        self.setupUi(self)
        self.model1 = torch.hub.load("./", "custom", path="runs/train/exp5/weights/best.pt", source="local")  #放模型的位置
        self.model2 = torch.hub.load("./", "custom", path="runs/train/exp5/weights/best.pt", source="local")  #放模型的位置
        self.model3 = torch.hub.load("./", "custom", path="runs/train/exp5/weights/best.pt", source="local")  #放模型的位置
        self.bind_slots()

    def image_pred(self, file_path, model):
        print("预测了图片")
        result = model(file_path)
        image = result.render()[0]
        return convert2QImage(image)
        pass

    def on_maskdatasets_clicked(self):
        print("点击了mask数据集")
        file_path = QFileDialog.getOpenFileName(self,dir=" ")
        if file_path[0]:
            file_path=file_path[0]
            QImage = self.image_pred(file_path,self.model1)
            self.inputlabel.setPixmap(QPixmap(file_path))     #输入框的名字
            self.detectlabel.setPixmap(QPixmap.fromImage(QImage)) #检测框的名字
        # print(file_path)
        pass

    def on_NEUDET_clicked(self):
        print("点击了NEU-DET数据集")
        file_path = QFileDialog.getOpenFileName(self, dir=" ")
        if file_path[0]:
            file_path = file_path[0]
            QImage = self.image_pred(file_path, self.model1)
            self.inputlabel.setPixmap(QPixmap(file_path))  # 输入框的名字
            self.detectlabel.setPixmap(QPixmap.fromImage(QImage))  # 检测框的名字
        # print(file_path)
        pass

    def on_animal_clicked(self):
        print("点击了animal数据集")
        file_path = QFileDialog.getOpenFileName(self, dir=" ")
        if file_path[0]:
            file_path = file_path[0]
            QImage = self.image_pred(file_path, self.model1)
            self.inputlabel.setPixmap(QPixmap(file_path))  # 输入框的名字
            self.detectlabel.setPixmap(QPixmap.fromImage(QImage))  # 检测框的名字
        # print(file_path)
        pass

    def bind_slots(self):
        self.maskDataset.clicked.connect(self.on_maskdatasets_clicked)
        self.NEUDET.clicked.connect(self.on_NEUDET_clicked)
        self.Aninal.clicked.connect(self.on_animal_clicked)



if __name__ == "__main__":
    app = QApplication(sys.argv)

    window = MainWindow()
    window.show()

    app.exec()