"""Listen to Astra excerpts, label the current session, and manage reusable references."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QCompleter, QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox,
    QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

from . import astra, config, speakers, transcriber, voice_index
from .theme import icon


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("muted")
    label.setWordWrap(True)
    label.setTextFormat(Qt.PlainText)
    return label


class SegmentDialog(QDialog):
    """Edit only the selected utterances, independently of global speaker aliases."""

    def __init__(self, output: Path, segments: list[str], parent=None):
        super().__init__(parent)
        self.output = output
        self.segments = segments
        state = transcriber.load_state(output)
        if "timeline" not in state.get("tracks", {}):
            raise ValueError("找不到本场 Astra 转写记录。")
        self.setWindowTitle("修正讲话人")
        self.setMinimumWidth(410)
        layout = QVBoxLayout(self)
        summary = "、".join(segments[:6]) + ("…" if len(segments) > 6 else "")
        layout.addWidget(QLabel(f"已选 {len(segments)} 段（{summary}）"))
        item = speakers.review_items(state).get(segments[0]) if len(segments) == 1 else None
        self.target = QComboBox()
        self.target.addItem("请选择正确的讲话人", "")
        if item:
            best = item["suggestion"]
            current = item["current"] or item["label"]
            score = item.get("expected_score")
            hint = f"原归属 {current}" + (f"（{score:.3f}）" if score is not None else "")
            layout.addWidget(_hint(hint + f"  ·  声纹建议 {best['name']}（{best['score']:.3f}）"
                                   "\n相似度仅供比较。请回听后确认。"))
            self.target.addItem(f"采纳声纹建议 · {best['name']}", "accept_suggestion")
            self.target.addItem(f"确认原归属 · {current}", "keep")
            self.suggested_name = best["name"]
        display = speakers.names(state)
        for label in speakers.session_labels(state):
            self.target.addItem(f"{label}   {display.get(label) or '未标定'}", label)
        self.target.addItem("其他讲话人，输入姓名…", "new")
        self.target.addItem("无法确认，标为 UNKNOWN", "UNKNOWN")
        self.target.addItem("恢复各段原始讲话人编号", "restore")
        layout.addWidget(self.target)
        self.name = QLineEdit()
        self.name.setMaxLength(40)
        self.name.setPlaceholderText("输入姓名或别名，已有同名讲话人会沿用本场编号")
        self.name.setCompleter(QCompleter([p["name"] for p in speakers.library().values()], self.name))
        self.name.hide()
        layout.addWidget(self.name)
        layout.addWidget(_hint("只修改所选语段，同步更新本场原稿和润色稿。其他发言和讲话人库保持不变。"))
        self.error = _hint("")
        self.error.setObjectName("errorBanner")
        self.error.hide()
        layout.addWidget(self.error)
        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.save_btn = QPushButton("保存修正")
        self.save_btn.setObjectName("primary")
        self.save_btn.setDefault(True)
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save)
        buttons.addWidget(self.save_btn)
        layout.addLayout(buttons)
        self.target.currentIndexChanged.connect(self.update_choice)
        self.name.textChanged.connect(self.update_choice)

    def update_choice(self):
        value = self.target.currentData()
        self.name.setVisible(value == "new")
        self.save_btn.setEnabled(bool(value and (value != "new" or self.name.text().strip())))

    def save(self):
        target = self.target.currentData()
        try:
            if target == "keep":
                speakers.keep_segment(self.output, self.segments[0])
            else:
                name = self.name.text().strip() if target == "new" else ""
                if target == "accept_suggestion":
                    name = self.suggested_name
                speakers.correct_segments(self.output, self.segments, None if target == "restore" else target,
                                          name=name)
        except (OSError, ValueError) as exc:
            self.error.setText(str(exc))
            self.error.show()
            return
        self.accept()


class SpeakerDialog(QDialog):
    completed = Signal(object)

    def __init__(self, session: Path | None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Astra 讲话人")
        self.resize(870, 565)
        self.busy = False
        self.completed.connect(self.finish_task)
        self.output = config.result_dir(session, config.ASTRA_MODEL) if session else None
        self.state = transcriber.load_state(self.output) if self.output else {}
        self.labels = speakers.session_labels(self.state)
        self.playing = False

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        current, library = QWidget(), QWidget()
        self.tabs.addTab(current, "本场标定")
        self.tabs.addTab(library, "讲话人库")
        row = QHBoxLayout(current)
        row.setSpacing(18)
        self.people = QListWidget()
        self.people.setFixedWidth(215)
        left = QVBoxLayout()
        left.addWidget(self.people)
        self.refresh_btn = QPushButton("本场重新匹配")
        self.refresh_btn.clicked.connect(lambda: self.rematch(False))
        self.batch_btn = QPushButton("确认本场自动匹配")
        self.batch_btn.clicked.connect(self.confirm_all)
        left.addWidget(self.refresh_btn)
        left.addWidget(self.batch_btn)
        row.addLayout(left)
        column = QVBoxLayout()
        column.setSpacing(8)
        row.addLayout(column, 1)

        def section(title):
            heading = QLabel(title)
            heading.setObjectName("title")
            column.addWidget(heading)

        section("本场录音")
        self.info = _hint("")
        column.addWidget(self.info)
        self.clips = QComboBox()
        clips = QHBoxLayout()
        clips.addWidget(self.clips, 1)
        self.preview = QPushButton(icon("play"), "试听选中片段")
        self.preview.clicked.connect(self.preview_sample)
        clips.addWidget(self.preview)
        column.addLayout(clips)
        column.addSpacing(4)
        section("声纹候选")
        self.ranking = _hint("")
        column.addWidget(self.ranking)
        candidates = QHBoxLayout()
        self.candidates = QComboBox()
        self.candidates.activated.connect(self.choose_candidate)
        candidates.addWidget(self.candidates, 1)
        self.listen_ref = QPushButton(icon("play"), "试听候选")
        self.listen_ref.clicked.connect(self.listen_candidate)
        candidates.addWidget(self.listen_ref)
        self.review_btn = QPushButton("Astra 复核…")
        self.review_btn.clicked.connect(self.review)
        candidates.addWidget(self.review_btn)
        column.addLayout(candidates)
        column.addSpacing(4)
        section("讲话人姓名")
        self.name = QLineEdit()
        self.name.setMaxLength(40)
        self.name.setPlaceholderText("输入姓名或便于辨认的别名")
        column.addWidget(self.name)
        local = QHBoxLayout()
        self.apply_btn = QPushButton("仅保存本场姓名")
        self.apply_btn.setObjectName("secondary")
        self.apply_btn.clicked.connect(lambda: self.save_name())
        self.clear_btn = QPushButton("清除本场姓名")
        self.clear_btn.clicked.connect(lambda: self.save_name(clear=True))
        local.addWidget(self.apply_btn)
        local.addWidget(self.clear_btn)
        column.addLayout(local)
        self.use_all = QCheckBox("确认该编号的全部试听片段均属于此人，一并入库")
        column.addWidget(self.use_all)
        self.enroll_btn = QPushButton("确认姓名并追加样本")
        self.enroll_btn.setObjectName("primary")
        self.enroll_btn.clicked.connect(lambda: self.save_name(enroll=True))
        column.addWidget(self.enroll_btn)
        column.addWidget(_hint("选候选人或手动输入姓名。确认后只追加选中的片段，同名归入已有档案。"
                               "声纹检索在本机完成，只有点击 Astra 复核才会发送库内样本。"))
        column.addStretch()

        lib = QVBoxLayout(library)
        self.summary = _hint("")
        lib.addWidget(self.summary)
        self.install_btn = QPushButton("安装 ERes2NetV2 中文声纹模型（约 71 MB）")
        self.install_btn.setObjectName("secondary")
        self.install_btn.clicked.connect(self.install_model)
        lib.addWidget(self.install_btn)
        self.profiles = QListWidget()
        lib.addWidget(self.profiles)
        self.lib_clips = QComboBox()
        self.lib_clips.currentIndexChanged.connect(self.stop)
        lib.addWidget(self.lib_clips)
        actions = QHBoxLayout()
        self.play_ref = QPushButton(icon("play"), "试听样本")
        self.play_ref.clicked.connect(self.preview_profile)
        self.toggle_btn = QPushButton("停用")
        self.toggle_btn.clicked.connect(self.toggle)
        self.delete_btn = QPushButton("删除所选片段")
        self.delete_btn.clicked.connect(self.remove)
        self.delete_all = QPushButton("删除讲话人")
        self.delete_all.setObjectName("danger")
        self.delete_btn.setObjectName("danger")
        self.delete_all.clicked.connect(lambda: self.remove(all_clips=True))
        for b in (self.play_ref, self.toggle_btn, self.delete_btn, self.delete_all):
            actions.addWidget(b)
        lib.addLayout(actions)
        history = QPushButton("重新匹配历史 Astra 会话…")
        history.clicked.connect(lambda: self.rematch(True))
        lib.addWidget(history)
        lib.addWidget(_hint("停用后不再参与新检索。删除库内样本不影响原始会话。历史匹配保留人工标定，"
                            "只处理已有 Astra 逐字稿，不调用转写接口。"))
        bottom = QHBoxLayout()
        self.message = _hint("")
        bottom.addWidget(self.message, 1)
        self.close_btn = QPushButton("关闭")
        self.close_btn.clicked.connect(self.accept)
        bottom.addWidget(self.close_btn)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        layout.addLayout(bottom)

        self.people.currentRowChanged.connect(self.select_person)
        self.profiles.currentRowChanged.connect(self.select_profile)
        self.tabs.currentChanged.connect(self.stop)
        self.clips.currentIndexChanged.connect(self.stop)
        self.finished.connect(self.stop)
        self.refresh_library()
        self.refresh_people(0)
        if not self.labels:
            self.tabs.setCurrentIndex(1)
        elif self.missing:
            self.info.setText("正在根据已有转写时间戳，从本机录音提取试听片段…")
            self.start_task("正在本地提取，无需重新转写或上传录音。",
                            lambda: (speakers.restore_samples(self.output, self.state), None))

    def refresh_people(self, row: int) -> None:
        self.missing = speakers.missing_samples(self.output, self.state) if self.labels else set()
        display = speakers.names(self.state) if self.labels else {}
        self.people.blockSignals(True)
        self.people.clear()
        for label in self.labels:
            self.people.addItem(f"{label}   {display.get(label) or '未标定'}")
        self.refresh_btn.setEnabled(bool(self.output and (self.output / "transcript.md").is_file()))
        self.batch_btn.setEnabled(bool(speakers.confirmable(self.state)))
        self.people.setCurrentRow(row)
        self.people.blockSignals(False)
        self.select_person(self.people.currentRow())

    def select_person(self, row: int) -> None:
        self.stop()
        self.clips.clear()
        self.use_all.setChecked(False)
        self.candidates.clear()
        self.ranking.clear()
        self.name.clear()
        self.message.clear()
        for widget in (self.name, self.apply_btn, self.clear_btn):
            widget.setEnabled(row >= 0)
        if row < 0:
            self.info.setText("本场暂无可标定的讲话人。请先用 Astra 完成转写。")
        else:
            label = self.labels[row]
            for clip in self.state.get("samples", {}).get(label, []):
                path = speakers.sample_path(self.output, clip)
                if path.is_file():
                    start = astra.clock(round(clip["start"] * 1000))
                    length = clip["end"] - clip["start"]
                    self.clips.addItem(f"{start}  ·  {config.TRACK_LABELS[clip['track']]}  ·  {length:.1f} 秒", str(path))
            if self.clips.count():
                self.info.setText(f"{label}   请试听并核对姓名，保存后同步更新本场原稿和润色稿。")
            elif label in self.missing:
                self.info.setText(f"{label} 有候选时间戳，尚未提取到试听片段。可重新打开窗口重试。")
            else:
                self.info.setText(f"{label} 的转写记录中没有独立发言候选，仍可填写本场姓名。")
            aliases = self.state.get("aliases", {})
            result = self.state.get("recognition", {}).get(label, {})
            items = [c for c in result.get("top", []) if self.data.get(c["id"], {}).get("enabled")
                     and any(sample["key"] == c["clip"] for sample in self.data[c["id"]]["samples"])]
            for i, item in enumerate(items, 1):
                self.candidates.addItem(f"{i}.  {item['name']}    {item['score']:.3f}", item)
            status = {"auto": "自动匹配", "review": "请核对", "unknown": "可能为新人"}.get(result.get("status"))
            if items:
                version = self.state.get("encoder", "")
                engine = ("离线特征" if version == voice_index.FALLBACK else
                          "ERes2NetV2" if version.startswith(voice_index.MODEL) else "历史结果，请重新匹配")
                self.ranking.setText(f"{engine} · {status} · 前三候选（相似度不是概率）")
            else:
                self.ranking.setText("暂无候选。可手动输入姓名，或在标定后重新匹配。")
            if "recognition" in self.state:
                proposed = items[0]["name"] if items and items[0] == result["top"][0] and status == "自动匹配" else ""
            else:
                proposed = speakers.matches(self.state["tracks"][astra.TIMELINE]["parts"]).get(label, {}).get("name", "")
            self.name.setText(aliases.get(label, proposed))
            self.message.setText(self.state.get("index_warning", ""))
        for widget in (self.clips, self.preview, self.enroll_btn):
            widget.setEnabled(bool(self.clips.count()))
        self.use_all.setEnabled(self.clips.count() > 1)
        for widget in (self.candidates, self.listen_ref, self.review_btn):
            widget.setEnabled(bool(self.candidates.count() and self.clips.count()))

    def choose_candidate(self, row: int) -> None:
        self.name.setText(self.candidates.itemData(row)["name"])

    def listen_candidate(self) -> None:
        self.play(str(speakers.profile_path(self.candidates.currentData()["clip"])))

    def start_task(self, message, work) -> None:
        self.stop()
        self.busy = True
        self.tabs.setEnabled(False)
        self.close_btn.setEnabled(False)
        self.message.setText(message)

        def run():
            try:
                result = work()
            except Exception as exc:
                result = (f"操作失败：{exc}", None)
            self.completed.emit(result)

        threading.Thread(target=run, daemon=True).start()

    def reject(self) -> None:
        if not self.busy:
            super().reject()

    def finish_task(self, result) -> None:
        self.busy = False
        self.tabs.setEnabled(True)
        self.close_btn.setEnabled(True)
        msg, suggestion = result
        if suggestion is None:
            self.state = transcriber.load_state(self.output) if self.output else {}
            self.refresh_library()
            self.refresh_people(max(0, self.people.currentRow()))
        elif suggestion:
            self.name.setText(suggestion)
        self.message.setText(msg)

    def install_model(self) -> None:
        def install():
            voice_index.install_model()
            lookup = speakers.index()
            if lookup.encoder.version == voice_index.FALLBACK:
                raise ValueError(lookup.encoder.warning)
            return f"已安装 ERes2NetV2，已为 {len(lookup.vectors)} 位讲话人建立索引。可重新匹配已有会话。", None
        self.start_task("正在检查下载目录、安装模型并重建索引…", install)

    def rematch(self, history: bool) -> None:
        if history and QMessageBox.question(self, "本地重新匹配",
                "将更新所有历史 Astra 稿件的自动姓名，保留人工标定。确定继续吗？") != QMessageBox.Yes:
            return

        def run():
            lookup = speakers.index()
            if not lookup.vectors and lookup.skipped_references:
                return "已启用的样本均无法读取，保留原有匹配结果。", None
            outputs = config.sessions_dir().glob("*/astra") if history else [self.output]
            done = failed = 0
            for output in outputs:
                try:
                    done += int(speakers.refresh(output, lookup))
                except (ValueError, OSError, KeyError):
                    failed += 1
            note = lookup.encoder.warning if lookup.vectors else "没有启用的样本，已清除自动匹配。"
            return f"本地匹配完成，更新 {done} 场，失败 {failed} 场。{note}", None

        self.start_task("正在本机计算声纹并匹配…", run)

    def review(self) -> None:
        key = config.get_api_key()[0]
        if not key:
            self.message.setText("请在设置中填写 API Key。")
            return
        if QMessageBox.question(self, "请求 Astra 复核",
                "将发送最多两条本场录音及三位候选人的参考声音给 OpenAI，不附姓名或分数。"
                "本次请求会产生 API 费用。继续吗？") != QMessageBox.Yes:
            return
        label = self.labels[self.people.currentRow()]

        def run():
            suggestion = astra.review_match(self.output, label, key)
            return (f"Astra 建议 {suggestion}，请试听后确认。" if suggestion else "Astra 无法确定。", suggestion)

        self.start_task("正在复核选中讲话人…", run)

    def confirm_all(self) -> None:
        ready = speakers.confirmable(self.state)
        if not ready:
            return
        summary = "、".join(f"{k} {v}" for k, v in ready.items())
        if QMessageBox.question(self, "确认自动匹配",
                f"确认下列 {len(ready)} 个编号并将对应的全部试听片段加入库？请先排除错误匹配。\n{summary}") != QMessageBox.Yes:
            return

        def run():
            for label, name in ready.items():
                speakers.confirm(self.output, label, name, self.state["samples"][label])
            return f"已确认 {len(ready)} 个编号。", None

        self.start_task("正在保存已确认样本…", run)

    def save_name(self, *, enroll=False, clear=False) -> None:
        self.stop()
        row = self.people.currentRow()
        name = "" if clear else self.name.text().strip()
        if not name and not clear:
            self.message.setText("请先填写姓名或别名。")
            return
        try:
            if enroll:
                label = self.labels[row]
                clips = [c for c in self.state["samples"][label] if self.use_all.isChecked()
                         or str(speakers.sample_path(self.output, c)) == self.clips.currentData()]
                speakers.confirm(self.output, label, name, clips)
                self.refresh_library()
            else:
                speakers.assign(self.output, self.labels[row], name)
            self.state = transcriber.load_state(self.output)
            self.refresh_people(row)
            self.message.setText("已确认，重复片段会自动去重。" if enroll else "本场姓名已更新。")
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.message.setText(str(exc))

    def refresh_library(self) -> None:
        self.data = speakers.library()
        self.keys = sorted(self.data, key=lambda k: self.data[k]["name"].casefold())
        self.profiles.clear()
        for key in self.keys:
            p = self.data[key]
            self.profiles.addItem(f"{p['name']}    ·    {len(p['samples'])} 段    ·    {'已启用' if p['enabled'] else '已停用'}")
        completer = QCompleter([self.data[key]["name"] for key in self.keys], self.name)
        completer.setCaseSensitivity(Qt.CaseInsensitive)
        completer.setFilterMode(Qt.MatchContains)
        self.name.setCompleter(completer)
        active = sum(p["enabled"] for p in self.data.values())
        total, first, top3 = voice_index.stats()
        installed = voice_index.model_path().is_file()
        self.install_btn.setVisible(not installed or "加载失败" in self.state.get("index_warning", ""))
        engine = "ERes2NetV2" if installed else "离线特征（仅推荐）"
        self.summary.setText(f"{engine}  ·  启用 {active} / 共 {len(self.keys)} 人  ·  已反馈 {total} 次，"
                             f"首选命中 {first} 次，前三命中 {top3} 次")
        self.profiles.setCurrentRow(0)
        self.select_profile(self.profiles.currentRow())

    def select_profile(self, row: int) -> None:
        self.stop()
        self.lib_clips.clear()
        for button in (self.play_ref, self.toggle_btn, self.delete_btn, self.delete_all, self.lib_clips):
            button.setEnabled(row >= 0)
        if row >= 0:
            profile = self.data[self.keys[row]]
            self.toggle_btn.setText("停用" if profile["enabled"] else "启用")
            for i, clip in enumerate(profile["samples"], 1):
                track = config.TRACK_LABELS.get(clip.get("track"), "历史片段")
                self.lib_clips.addItem(f"样本 {i}  ·  {track}  {clip.get('origin','')}", clip["key"])

    def toggle(self) -> None:
        key = self.keys[self.profiles.currentRow()]
        try:
            speakers.enable(key, not self.data[key]["enabled"])
            self.refresh_library()
            self.profiles.setCurrentRow(self.keys.index(key))
            self.refresh_people(self.people.currentRow())
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.message.setText(str(exc))

    def remove(self, *, all_clips=False) -> None:
        key = self.keys[self.profiles.currentRow()]
        target = "全部样本和档案" if all_clips or self.lib_clips.count() == 1 else "选中的片段"
        if QMessageBox.question(self, "删除参考样本", f"删除“{self.data[key]['name']}”的{target}？"
                                "历史稿件和会话片段会保留。") != QMessageBox.Yes:
            return
        self.stop()
        try:
            speakers.remove(key, None if all_clips else self.lib_clips.currentData())
            self.refresh_library()
            self.refresh_people(self.people.currentRow())
            self.message.setText("已删除参考样本。")
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.message.setText(str(exc))

    def preview_sample(self) -> None:
        self.play(self.clips.currentData())

    def preview_profile(self) -> None:
        self.play(str(speakers.profile_path(self.lib_clips.currentData())))

    def play(self, filename: str) -> None:
        self.stop()
        try:
            import winsound
            winsound.PlaySound(filename, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            self.playing = True
            self.message.clear()
        except (RuntimeError, OSError, ImportError) as exc:
            self.message.setText(f"无法播放样本：{exc}")

    def stop(self, *_args) -> None:
        if self.playing:
            import winsound
            winsound.PlaySound(None, 0)
            self.playing = False
