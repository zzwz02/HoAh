"""Modeless image generation and editing window."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QPlainTextEdit, QProgressBar, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from . import config, imaging
from .theme import icon


class ImagePreview(QLabel):
    def __init__(self) -> None:
        super().__init__("生成或编辑后的图片会显示在这里。")
        self.original = QPixmap()
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(260, 260)
        self.setContentsMargins(12, 12, 12, 12)
        self.setStyleSheet("background: white; color: #61748a; border: 1px solid #dfe6ee; border-radius: 12px;")

    def show_image(self, content: bytes) -> bool:
        self.original.loadFromData(content)
        if self.original.isNull():
            self.setText("无法预览，可以保存原始文件。")
            return False
        self._fit()
        return True

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        if not self.original.isNull():
            self.setPixmap(self.original.scaled(self.contentsRect().size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class ImageDialog(QDialog):
    completed = Signal(object, str)

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle("图片生成与编辑")
        self.resize(850, 510)
        self.result: imaging.ImageResult | None = None
        self.busy = False

        layout = QVBoxLayout(self)
        body = QHBoxLayout()
        body.setSpacing(14)
        layout.addLayout(body, 1)

        self.inputs = QFrame()
        self.inputs.setObjectName("panel")
        form = QFormLayout(self.inputs)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFormAlignment(Qt.AlignTop)
        form.setVerticalSpacing(10)
        self.mode = QComboBox()
        self.mode.addItems(("生成图片", "编辑图片"))
        form.addRow("操作", self.mode)

        self.source_edit = QLineEdit()
        self.source_edit.setReadOnly(True)
        self.source_edit.setPlaceholderText("PNG、JPEG 或 WebP")
        browse = QPushButton("选择…")
        browse.setAutoDefault(False)
        browse.clicked.connect(self.choose_source)
        self.source_row = QWidget()
        source_layout = QHBoxLayout(self.source_row)
        source_layout.setContentsMargins(0, 0, 0, 0)
        source_layout.addWidget(self.source_edit, 1)
        source_layout.addWidget(browse)
        form.addRow("原图", self.source_row)

        self.prompt = QPlainTextEdit()
        self.prompt.setFixedHeight(122)
        form.addRow("提示词", self.prompt)

        self.size = QComboBox()
        self.size.setEditable(True)
        self.size.setInsertPolicy(QComboBox.NoInsert)
        self.size.addItems(("auto", "1024x1024", "1536x1024", "1024x1536", "1536x864", "3840x2160"))
        self.size.setToolTip("输入宽 × 高（像素），例如 1536x864，或使用 auto。")
        form.addRow("尺寸", self.size)

        self.quality = QComboBox()
        self.quality.addItems(imaging.QUALITIES)
        form.addRow("质量", self.quality)
        self.output_format = QComboBox()
        self.output_format.addItems(imaging.FORMATS)
        form.addRow("格式", self.output_format)
        self.background = QComboBox()
        for value, label in zip(imaging.BACKGROUNDS, ("自动", "不透明", "透明")):
            self.background.addItem(label, value)
        self.background.setToolTip("透明背景支持 PNG 和 WebP。")
        form.addRow("背景", self.background)

        model = QLabel(imaging.MODEL)
        model.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        model.setObjectName("muted")
        form.addRow("模型", model)
        body.addWidget(self.inputs, 2)
        self.preview = ImagePreview()
        body.addWidget(self.preview, 3)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)
        actions = QHBoxLayout()
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        actions.addWidget(self.status, 1)
        self.save_btn = QPushButton("保存图片…")
        self.save_btn.setAutoDefault(False)
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_image)
        actions.addWidget(self.save_btn)
        self.run_btn = QPushButton()
        self.run_btn.setIcon(icon("spark", "white"))
        self.run_btn.setAutoDefault(False)
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self.start)
        actions.addWidget(self.run_btn)
        layout.addLayout(actions)

        self.mode.currentIndexChanged.connect(self.update_mode)
        self.output_format.currentIndexChanged.connect(self.update_formats)
        self.background.currentIndexChanged.connect(self.update_formats)
        self.completed.connect(self.finish)
        self.update_mode()
        self.update_formats()

    def update_mode(self) -> None:
        editing = self.mode.currentIndex() == 1
        form = self.inputs.layout()
        form.setRowVisible(self.source_row, editing)
        self.prompt.setPlaceholderText("描述要修改的内容和要保留的细节" if editing else "描述要生成的图片")
        self.run_btn.setText("编辑图片" if editing else "生成图片")

    def update_formats(self) -> None:
        transparent = self.background.currentData() == "transparent"
        format_model = self.output_format.model()
        for index, name in enumerate(imaging.FORMATS):
            format_model.item(index).setEnabled(not transparent or name in imaging.TRANSPARENT_FORMATS)
        index = self.background.findData("transparent")
        self.background.model().item(index).setEnabled(self.output_format.currentText() in imaging.TRANSPARENT_FORMATS)

    def choose_source(self) -> None:
        name, _ = QFileDialog.getOpenFileName(
            self, "选择要编辑的原图", self.source_edit.text(), "图片 (*.png *.jpg *.jpeg *.webp)",
        )
        if name:
            self.source_edit.setText(name)
            self.source_edit.setToolTip(name)

    def start(self) -> None:
        if self.busy:
            return
        key, _ = config.get_api_key()
        if not key:
            self.set_status("请在主窗口的“设置…”中填写 OpenAI API Key。", error=True)
            return
        source = None
        if self.mode.currentIndex() == 1:
            if not self.source_edit.text():
                self.set_status("请选择要编辑的原图。", error=True)
                return
            source = Path(self.source_edit.text())

        prompt = self.prompt.toPlainText()
        options = {
            "source": source,
            "size": self.size.currentText(),
            "quality": self.quality.currentText(),
            "output_format": self.output_format.currentText(),
            "background": self.background.currentData(),
        }

        def work() -> None:
            try:
                result = imaging.create_image(prompt, key, **options)
            except imaging.ImageError as exc:
                self.completed.emit(None, str(exc))
            else:
                self.completed.emit(result, "")

        self.set_busy(True)
        self.set_status("正在编辑图片…" if source else "正在生成图片…")
        threading.Thread(target=work, daemon=True).start()

    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.inputs.setEnabled(not busy)
        self.run_btn.setEnabled(not busy)
        self.save_btn.setEnabled(not busy and self.result is not None)
        self.progress.setVisible(busy)

    def set_status(self, message: str, *, error: bool = False) -> None:
        self.status.setStyleSheet("color: #d0392f;" if error else "")
        self.status.setText(message)

    def finish(self, result: imaging.ImageResult | None, error: str) -> None:
        self.set_busy(False)
        if result is None:
            self.set_status(error, error=True)
            return
        self.result = result
        previewed = self.preview.show_image(result.content)
        self.save_btn.setEnabled(True)
        if previewed:
            self.set_status("已完成。GIF 预览显示首帧。" if result.output_format == "gif" else "已完成。")
        else:
            self.set_status("已完成，可以保存原始文件。")

    def save_image(self) -> None:
        result = self.result
        if result is None:
            return
        extension = result.output_format
        dialog = QFileDialog(self, "保存图片")
        dialog.setAcceptMode(QFileDialog.AcceptSave)
        dialog.setNameFilter(f"{extension.upper()} (*.{extension})")
        dialog.setDefaultSuffix(extension)
        dialog.selectFile(f"image.{extension}")
        if not dialog.exec():
            return
        filename = dialog.selectedFiles()[0]
        extensions = {".jpeg", ".jpg"} if extension == "jpeg" else {f".{extension}"}
        if Path(filename).suffix.lower() not in extensions:
            self.set_status(f"请使用 .{extension} 扩展名保存此图片。", error=True)
            return
        output = QSaveFile(filename)
        if not output.open(QIODevice.WriteOnly) or output.write(result.content) != len(result.content) or not output.commit():
            self.set_status(f"保存失败：{output.errorString()}", error=True)
            return
        self.set_status(f"已保存：{filename}")
