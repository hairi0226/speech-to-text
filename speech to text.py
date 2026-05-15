# -*- coding: utf-8 -*-
import os
import sys
from datetime import datetime
from collections import Counter

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import psutil
try:
    from pynvml import nvmlInit, nvmlDeviceGetHandleByIndex, nvmlDeviceGetUtilizationRates, nvmlDeviceGetMemoryInfo
    nvmlInit()
    GPU_AVAILABLE = True
except Exception:
    GPU_AVAILABLE = False

from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QTextEdit, QFileDialog, QLabel, QComboBox, QProgressBar,
    QMessageBox, QCheckBox, QSpinBox, QFrame, QSizePolicy,
    QListWidget, QListWidgetItem,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QUrl
from PyQt5.QtGui import QTextCursor, QFont, QDragEnterEvent, QDropEvent
from faster_whisper import WhisperModel
from docx import Document

SUPPORTED_EXT = ('.mp3', '.wav', '.m4a', '.mp4', '.flac', '.mkv',
                 '.ogg', '.aac', '.mov', '.avi', '.wmv', '.webm', '.ts', '.wma')

TRANSCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transcripts")

# ── 颜色常量 ───────────────────────────────────────────────
BG       = "#f0f4f8"
BG2      = "#ffffff"
BG3      = "#e8edf3"
ACCENT   = "#5b52e8"
ACCENT2  = "#16a34a"
WARN     = "#d97706"
DANGER   = "#dc2626"
TEXT     = "#1e293b"
SUBTEXT  = "#64748b"
BORDER   = "#cbd5e1"


# ══════════════════════════════════════════════════════════
# 转录线程
# ══════════════════════════════════════════════════════════
class TranscribeWorker(QThread):
    progress_sig = pyqtSignal(float, str)
    segment_sig  = pyqtSignal(str)
    finished_sig = pyqtSignal(str, bool)

    def __init__(self, file_path, model_path, device, use_vad, language,
                 beam_size, diarize=False, n_speakers=0):
        super().__init__()
        self.file_path  = file_path
        self.model_path = model_path
        self.device     = device
        self.use_vad    = use_vad
        self.language   = language
        self.beam_size  = beam_size
        self.diarize    = diarize
        self.n_speakers = n_speakers
        self._stop      = False

    def stop(self):
        self._stop = True

    def _speaker_labels(self, seg_list):
        try:
            import numpy as np
            from resemblyzer import VoiceEncoder, preprocess_wav
            from sklearn.cluster import AgglomerativeClustering

            self.progress_sig.emit(95, "正在分析说话人…")
            encoder = VoiceEncoder("cpu")
            wav = preprocess_wav(self.file_path)

            embeds, valid = [], []
            for i, seg in enumerate(seg_list):
                s = int(seg.start * 16000)
                e = int(seg.end   * 16000)
                chunk = wav[s:min(e, len(wav))]
                if len(chunk) < 4800:
                    embeds.append(np.zeros(256))
                    valid.append(False)
                else:
                    embeds.append(encoder.embed_utterance(chunk))
                    valid.append(True)

            n_valid = sum(valid)
            if n_valid < 2:
                return [0] * len(seg_list)

            X = np.array(embeds)
            n = self.n_speakers if self.n_speakers >= 2 else max(2, min(n_valid // 8 + 2, 6))
            n = min(n, n_valid)
            labels = AgglomerativeClustering(
                n_clusters=n, metric="cosine", linkage="average"
            ).fit_predict(X)
            return labels.tolist()
        except Exception as ex:
            self.progress_sig.emit(95, f"说话人分析失败：{ex}")
            return [0] * len(seg_list)

    _HALLUCINATION_PHRASES = [
        "amara.org",
        "由 amara",
        "字幕由",
        "subtitles by the amara",
        "subscribed to",
        "please subscribe",
        "thanks for watching",
    ]

    @staticmethod
    def _is_hallucination(txt):
        tl = txt.strip().lower()
        for phrase in TranscribeWorker._HALLUCINATION_PHRASES:
            if phrase in tl:
                return True
        words = txt.split()
        if len(words) < 8:
            return False
        counts = Counter(words)
        top_freq = counts.most_common(1)[0][1]
        unique_ratio = len(counts) / len(words)
        # 单个词占超过50%，或唯一词占比低于25%，视为重复幻觉
        return top_freq / len(words) > 0.5 or unique_ratio < 0.25

    def run(self):
        try:
            self.progress_sig.emit(5, "正在加载模型…")
            compute = "float16" if self.device == "cuda" else "int8"
            model = WhisperModel(self.model_path, device=self.device,
                                 device_index=0, compute_type=compute,
                                 local_files_only=True)

            self.progress_sig.emit(15, "模型就绪，读取音频…")
            vad_params = dict(min_silence_duration_ms=500, speech_pad_ms=400,
                              threshold=0.3) if self.use_vad else {}
            lang = None if self.language == "自动检测" else self.language
            _prompts = {"ko": "안녕하세요.", "zh": "你好。", "ja": "こんにちは。", "en": "Hello."}

            segments_gen, info = model.transcribe(
                self.file_path, beam_size=self.beam_size,
                vad_filter=self.use_vad,
                vad_parameters=vad_params if self.use_vad else None,
                condition_on_previous_text=False,
                initial_prompt=_prompts.get(lang),
                language=lang, task="transcribe",
                temperature=[0.0, 0.2, 0.4],
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.4,
                word_timestamps=False,
            )

            total    = info.duration
            detected = info.language
            self.progress_sig.emit(20, f"语言: {detected}  时长: {total:.1f}s")

            header = f"[语言: {detected}  时长: {total:.1f}s]\n\n"
            full   = header
            self.segment_sig.emit(header)

            seg_list, _repeat_buf, _skip = [], [], 0
            for seg in segments_gen:
                if self._stop:
                    self.finished_sig.emit(full + "\n[已取消]", False)
                    return
                txt = seg.text.strip()
                if not txt:
                    continue
                # 检测段内大量重复（幻觉）
                if self._is_hallucination(txt):
                    _skip += 1
                    continue
                # 检测连续相同段
                _repeat_buf.append(txt)
                if len(_repeat_buf) > 3: _repeat_buf.pop(0)
                if len(_repeat_buf) == 3 and len(set(_repeat_buf)) == 1:
                    _skip += 1
                    _repeat_buf.clear()
                    continue

                seg_list.append(seg)

                if not self.diarize:
                    line = f"[{seg.start:.1f}s – {seg.end:.1f}s]  {txt}\n"
                    full += line
                    self.segment_sig.emit(line)
                else:
                    self.progress_sig.emit(min(20 + seg.end / total * 70, 89),
                                           f"收集中… {seg.end:.1f}s / {total:.1f}s")
                    continue

                self.progress_sig.emit(min(20 + seg.end / total * 75, 94),
                                       f"{seg.end:.1f}s / {total:.1f}s")

            NAMES = "ABCDEFGH"
            if self.diarize and seg_list:
                labels = self._speaker_labels(seg_list)
                cur_spk = -1
                for seg, lbl in zip(seg_list, labels):
                    if lbl != cur_spk:
                        cur_spk = lbl
                        block = f"\n── 说话人 {NAMES[lbl % len(NAMES)]} ──\n"
                        full += block
                        self.segment_sig.emit(block)
                    line = f"[{seg.start:.1f}s – {seg.end:.1f}s]  {seg.text.strip()}\n"
                    full += line
                    self.segment_sig.emit(line)

            if _skip:
                note = f"\n[已跳过 {_skip} 处重复片段]"
                full += note
                self.segment_sig.emit(note)
            if len(full.strip()) < 80:
                note = "\n未检测到有效语音。建议关闭 VAD 后重试。"
                full += note
                self.segment_sig.emit(note)

            self.finished_sig.emit(full, True)
        except Exception as e:
            self.finished_sig.emit(f"运行失败：{e}", False)


# ══════════════════════════════════════════════════════════
# 拖放区域
# ══════════════════════════════════════════════════════════
class DropZone(QLabel):
    files_dropped = pyqtSignal(list)

    _IDLE  = f"border:2px dashed {BORDER}; border-radius:14px; background:{BG2}; color:{SUBTEXT};"
    _HOVER = f"border:2px dashed {ACCENT}; border-radius:14px; background:#ede9fe; color:{ACCENT};"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumHeight(90)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.set_idle()

    def set_idle(self):
        self.setStyleSheet(self._IDLE + " font-size:14px;")
        self.setText("📂  拖入音频 / 视频文件，或点击选择（支持多选）")

    def _set_hover(self):
        self.setStyleSheet(self._HOVER + " font-size:14px; font-weight:bold;")
        self.setText("🎵  松开即可加入队列")

    def set_file(self, path):
        name = os.path.basename(path)
        self.setStyleSheet(f"border:2px solid {ACCENT}; border-radius:14px;"
                           f" background:#ede9fe; color:{ACCENT}; font-size:13px; font-weight:bold;")
        self.setText(f"▶  正在转录：{name}")

    def mousePressEvent(self, _):
        self.files_dropped.emit([])

    def dragEnterEvent(self, e: QDragEnterEvent):
        if e.mimeData().hasUrls():
            valid = [u.toLocalFile() for u in e.mimeData().urls()
                     if u.toLocalFile().lower().endswith(SUPPORTED_EXT)]
            if valid:
                e.acceptProposedAction()
                self._set_hover()

    def dragLeaveEvent(self, _):
        self.set_idle()

    def dropEvent(self, e: QDropEvent):
        paths = [u.toLocalFile() for u in e.mimeData().urls()
                 if u.toLocalFile().lower().endswith(SUPPORTED_EXT)]
        self.set_idle()
        if paths:
            self.files_dropped.emit(paths)


# ══════════════════════════════════════════════════════════
# 主窗口
# ══════════════════════════════════════════════════════════
class SpeechToTextApp(QWidget):
    def __init__(self):
        super().__init__()
        self._queue        = []   # 待处理文件列表
        self._batch_total  = 0
        self._batch_done   = 0
        self.file          = ""
        self.worker        = None
        try:
            import torch
            self._cuda_ok = torch.cuda.is_available()
        except Exception:
            self._cuda_ok = False

        os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)

        self._apply_theme()
        self._build_ui()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_stats)
        self._timer.start(1000)

    def _apply_theme(self):
        self.setStyleSheet(f"""
            QWidget {{ background:{BG}; color:{TEXT}; font-family:'Microsoft YaHei',sans-serif; }}
            QComboBox {{ background:{BG2}; border:1px solid {BORDER}; border-radius:8px;
                         padding:4px 10px; color:{TEXT}; }}
            QComboBox QAbstractItemView {{ background:{BG2}; color:{TEXT};
                         selection-background-color:{ACCENT}; selection-color:white; }}
            QComboBox::drop-down {{ border:none; }}
            QSpinBox {{ background:{BG2}; border:1px solid {BORDER}; border-radius:8px;
                        padding:4px 6px; color:{TEXT}; }}
            QSpinBox::up-button {{ subcontrol-origin:border; subcontrol-position:top right;
                        width:18px; border-left:1px solid {BORDER};
                        border-top-right-radius:8px; background:{BG3}; }}
            QSpinBox::down-button {{ subcontrol-origin:border; subcontrol-position:bottom right;
                        width:18px; border-left:1px solid {BORDER};
                        border-bottom-right-radius:8px; background:{BG3}; }}
            QSpinBox::up-arrow {{ width:7px; height:7px; }}
            QSpinBox::down-arrow {{ width:7px; height:7px; }}
            QSpinBox::up-button:hover, QSpinBox::down-button:hover {{ background:{BORDER}; }}
            QTextEdit {{ background:{BG2}; border:1px solid {BORDER}; border-radius:10px;
                         color:{TEXT}; font-size:13px; padding:8px;
                         selection-background-color:{ACCENT}; selection-color:white; }}
            QProgressBar {{ background:{BG3}; border:1px solid {BORDER}; border-radius:6px;
                            height:8px; text-align:center; color:transparent; }}
            QProgressBar::chunk {{ background:qlineargradient(x1:0,y1:0,x2:1,y2:0,
                            stop:0 {ACCENT},stop:1 #818cf8); border-radius:6px; }}
            QCheckBox {{ color:{SUBTEXT}; spacing:6px; }}
            QCheckBox::indicator {{ width:16px; height:16px; border-radius:4px;
                            border:1px solid {BORDER}; background:{BG2}; }}
            QCheckBox::indicator:checked {{ background:{ACCENT}; border:1px solid {ACCENT}; }}
            QLabel {{ color:{TEXT}; }}
            QListWidget {{ background:{BG2}; border:1px solid {BORDER}; border-radius:8px;
                           color:{TEXT}; font-size:12px; outline:none; }}
            QListWidget::item {{ padding:4px 8px; border-radius:4px; }}
            QListWidget::item:selected {{ background:{ACCENT}; color:white; }}
            QScrollBar:vertical {{ background:{BG3}; width:6px; border-radius:3px; }}
            QScrollBar::handle:vertical {{ background:{BORDER}; border-radius:3px; min-height:30px; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
        """)

    def _build_ui(self):
        device_label = "GPU · CUDA" if self._cuda_ok else "CPU"
        self.setWindowTitle(f"AI 语音转文字  —  {device_label}")
        self.resize(960, 900)
        self.setMinimumSize(760, 720)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        # ── 顶部标题栏 ──────────────────────────────────
        header = QHBoxLayout()
        title = QLabel("AI 语音转文字")
        title.setStyleSheet(f"font-size:20px; font-weight:bold; color:{TEXT};")
        header.addWidget(title)
        header.addStretch()
        self._cpu_lbl  = self._stat_label("CPU --")
        self._gpu_lbl  = self._stat_label("GPU --")
        self._vram_lbl = self._stat_label("VRAM --")
        for lbl in (self._cpu_lbl, self._gpu_lbl, self._vram_lbl):
            header.addWidget(lbl)
        root.addLayout(header)
        root.addWidget(self._divider())

        # ── 拖放区域 ─────────────────────────────────────
        self._drop = DropZone()
        self._drop.files_dropped.connect(self._on_drop)
        root.addWidget(self._drop)

        # ── 文件队列 ─────────────────────────────────────
        queue_row = QHBoxLayout()
        queue_row.setSpacing(8)
        self._queue_lbl = QLabel("队列：0 个文件")
        self._queue_lbl.setStyleSheet(f"color:{SUBTEXT}; font-size:11px; font-weight:500;")
        queue_row.addWidget(self._queue_lbl)

        self._save_dir_lbl = QLabel(f"保存位置：{TRANSCRIPTS_DIR}")
        self._save_dir_lbl.setStyleSheet(f"color:{SUBTEXT}; font-size:10px;")
        self._save_dir_lbl.setWordWrap(False)
        queue_row.addWidget(self._save_dir_lbl, 1)

        btn_add = self._mk_btn("+ 批量添加", BG3, SUBTEXT, h=28)
        btn_add.setFixedWidth(90)
        btn_add.clicked.connect(self._add_files_dialog)
        queue_row.addWidget(btn_add)

        btn_clr = self._mk_btn("清空队列", BG3, DANGER, h=28)
        btn_clr.setFixedWidth(72)
        btn_clr.clicked.connect(self._clear_queue)
        queue_row.addWidget(btn_clr)
        root.addLayout(queue_row)

        self._queue_list = QListWidget()
        self._queue_list.setMaximumHeight(110)
        self._queue_list.setVisible(False)
        root.addWidget(self._queue_list)

        # ── 模型 + 参数行 ────────────────────────────────
        settings = QHBoxLayout()
        settings.setSpacing(12)

        settings.addWidget(self._sub("模型"))
        self._model_sel = QComboBox()
        self._model_sel.setMinimumWidth(180)
        self._refresh_models()
        settings.addWidget(self._model_sel, 2)

        settings.addWidget(self._divider_v())

        settings.addWidget(self._sub("语言"))
        self._lang = QComboBox()
        self._lang.addItems(["自动检测", "ko", "zh", "ja", "en"])
        self._lang.setCurrentText("ko")
        self._lang.setFixedWidth(90)
        settings.addWidget(self._lang)

        settings.addWidget(self._divider_v())

        settings.addWidget(self._sub("Beam"))
        self._beam = QSpinBox()
        self._beam.setRange(1, 10)
        self._beam.setValue(5)
        self._beam.setFixedWidth(56)
        settings.addWidget(self._beam)

        settings.addWidget(self._divider_v())

        self._vad = QCheckBox("VAD 过滤")
        self._vad.setChecked(True)
        self._vad.setToolTip("开启：适合纯人声对话  /  关闭：适合音乐歌曲")
        settings.addWidget(self._vad)

        settings.addWidget(self._divider_v())

        self._diarize = QCheckBox("分离说话人")
        self._diarize.setChecked(False)
        settings.addWidget(self._diarize)

        self._n_spk = QSpinBox()
        self._n_spk.setRange(0, 8)
        self._n_spk.setValue(0)
        self._n_spk.setFixedWidth(52)
        self._n_spk.setToolTip("0 = 自动判断")
        self._n_spk.setEnabled(False)
        self._diarize.stateChanged.connect(lambda s: self._n_spk.setEnabled(bool(s)))
        settings.addWidget(self._sub("人数"))
        settings.addWidget(self._n_spk)

        settings.addStretch()
        root.addLayout(settings)

        self._vad_tip = QLabel("VAD 开启 — 适合对话录音")
        self._vad_tip.setStyleSheet(f"color:{ACCENT2}; font-size:11px;")
        self._vad.stateChanged.connect(self._on_vad_change)
        root.addWidget(self._vad_tip)

        # ── 进度条 ───────────────────────────────────────
        self._bar = QProgressBar()
        self._bar.setFixedHeight(8)
        self._bar.setTextVisible(False)
        root.addWidget(self._bar)

        self._bar_label = QLabel("准备就绪")
        self._bar_label.setStyleSheet(f"font-size:11px; color:{SUBTEXT};")
        root.addWidget(self._bar_label)

        # ── 输出文本框 ───────────────────────────────────
        self._out = QTextEdit()
        self._out.setReadOnly(True)
        self._out.setPlaceholderText(
            "转录结果将实时显示在此…\n\n"
            "支持格式：MP3 · WAV · M4A · MP4 · MKV · MOV · AVI · FLAC · AAC · OGG 等\n"
            "可直接拖入单个或多个文件"
        )
        self._out.setFont(QFont("Microsoft YaHei", 12))
        root.addWidget(self._out, 1)

        # ── 底部按钮 ─────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self._btn_clear = self._mk_btn("清空", BG3, SUBTEXT)
        self._btn_clear.clicked.connect(lambda: self._out.clear())
        btn_row.addWidget(self._btn_clear)

        self._btn_copy = self._mk_btn("复制", BG3, SUBTEXT)
        self._btn_copy.clicked.connect(self._copy)
        btn_row.addWidget(self._btn_copy)

        self._btn_open_dir = self._mk_btn("打开保存目录", BG3, SUBTEXT)
        self._btn_open_dir.clicked.connect(self._open_transcripts_dir)
        btn_row.addWidget(self._btn_open_dir)

        btn_row.addStretch()

        self._btn_stop = self._mk_btn("⏹  停止", DANGER, "white", h=46)
        self._btn_stop.setVisible(False)
        self._btn_stop.clicked.connect(self._stop)
        btn_row.addWidget(self._btn_stop)

        self._btn_go = self._mk_btn("▶  开始转录", ACCENT, "white", h=46, bold=True)
        self._btn_go.setMinimumWidth(160)
        self._btn_go.clicked.connect(self._start)
        btn_row.addWidget(self._btn_go)

        root.addLayout(btn_row)

    # ── 小工具 ───────────────────────────────────────────
    def _stat_label(self, text):
        l = QLabel(text)
        l.setStyleSheet(f"background:{BG2}; color:{SUBTEXT}; font-size:11px;"
                        f" border:1px solid {BORDER}; border-radius:6px; padding:3px 10px;"
                        f" font-weight:500;")
        return l

    def _sub(self, text):
        l = QLabel(text)
        l.setStyleSheet(f"color:{SUBTEXT}; font-size:12px;")
        return l

    def _divider(self):
        f = QFrame(); f.setFrameShape(QFrame.HLine)
        f.setStyleSheet(f"color:{BORDER};"); f.setFixedHeight(1)
        return f

    def _divider_v(self):
        f = QFrame(); f.setFrameShape(QFrame.VLine)
        f.setStyleSheet(f"color:{BORDER};"); f.setFixedWidth(1)
        return f

    def _mk_btn(self, text, bg, fg, h=38, bold=False):
        b = QPushButton(text)
        b.setFixedHeight(h)
        weight = "bold" if bold else "normal"
        b.setStyleSheet(f"""
            QPushButton {{
                background:{bg}; color:{fg}; border:none;
                border-radius:9px; font-size:14px; font-weight:{weight};
                padding:0 18px;
            }}
            QPushButton:hover {{ background:{bg}dd; }}
            QPushButton:pressed {{ background:{bg}99; }}
            QPushButton:disabled {{ background:{BG3}; color:{BORDER}; }}
        """)
        return b

    # ── 模型列表 ──────────────────────────────────────────
    def _refresh_models(self):
        self._model_sel.clear()
        models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        os.makedirs(models_dir, exist_ok=True)
        dirs = sorted(d for d in os.listdir(models_dir)
                      if os.path.isdir(os.path.join(models_dir, d)))
        if dirs:
            self._model_sel.addItems(dirs)
        else:
            self._model_sel.addItem("⚠ 未发现模型，请检查 models 文件夹")

    # ── 硬件状态 ──────────────────────────────────────────
    def _update_stats(self):
        self._cpu_lbl.setText(f"CPU  {psutil.cpu_percent():.0f}%")
        if GPU_AVAILABLE:
            try:
                h = nvmlDeviceGetHandleByIndex(0)
                u = nvmlDeviceGetUtilizationRates(h)
                m = nvmlDeviceGetMemoryInfo(h)
                self._gpu_lbl.setText(f"GPU  {u.gpu}%")
                used  = m.used  // 1024**2
                total = m.total // 1024**2
                self._vram_lbl.setText(f"VRAM  {used}/{total} MB")
            except Exception:
                pass

    # ── 队列管理 ──────────────────────────────────────────
    def _enqueue(self, paths: list):
        added = 0
        for p in paths:
            if p and p not in self._queue:
                self._queue.append(p)
                added += 1
        if added:
            self._update_queue_ui()

    def _update_queue_ui(self):
        self._queue_list.clear()
        for i, p in enumerate(self._queue):
            name = os.path.basename(p)
            prefix = "▶ " if i == 0 and self.worker and self.worker.isRunning() else f"{i+1}. "
            self._queue_list.addItem(prefix + name)
        n = len(self._queue)
        self._queue_lbl.setText(f"队列：{n} 个文件")
        self._queue_list.setVisible(n > 0)

    def _clear_queue(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.warning(self, "提示", "转录进行中，请先停止后再清空队列")
            return
        self._queue.clear()
        self.file = ""
        self._drop.set_idle()
        self._update_queue_ui()
        self._bar_label.setText("队列已清空")

    def _add_files_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "批量选择文件", "",
            f"音视频文件 (*{' *'.join(SUPPORTED_EXT)})"
        )
        if paths:
            self._enqueue(paths)

    def _on_drop(self, paths: list):
        if not paths:
            paths, _ = QFileDialog.getOpenFileNames(
                self, "选择音视频文件", "",
                f"音视频文件 (*{' *'.join(SUPPORTED_EXT)})"
            )
        if paths:
            self._enqueue(paths)

    def _on_vad_change(self, state):
        if state:
            self._vad_tip.setText("VAD 开启 — 适合人声对话，音乐可能丢失内容")
            self._vad_tip.setStyleSheet(f"color:{WARN}; font-size:11px;")
        else:
            self._vad_tip.setText("VAD 关闭 — 适合音乐 / 歌曲")
            self._vad_tip.setStyleSheet(f"color:{ACCENT2}; font-size:11px;")

    # ── 转录控制 ──────────────────────────────────────────
    def _start(self):
        if not self._queue:
            QMessageBox.warning(self, "提示", "请先选择或拖入文件")
            return
        m = self._model_sel.currentText()
        if m.startswith("⚠"):
            QMessageBox.warning(self, "提示", "没有可用模型，请检查 models 文件夹")
            return
        self._batch_total = len(self._queue)
        self._batch_done  = 0
        self._process_next()

    def _process_next(self):
        if not self._queue:
            total = self._batch_total
            self._batch_total = 0
            self._batch_done  = 0
            self.setWindowTitle("AI 语音转文字  —  全部完成")
            self._bar_label.setText(f"全部完成，共 {total} 个文件，已保存至 transcripts 文件夹")
            self._drop.set_idle()
            self._btn_go.setEnabled(True)
            self._btn_stop.setVisible(False)
            return

        self.file = self._queue[0]
        self._drop.set_file(self.file)
        self._update_queue_ui()
        if self._batch_done == 0:
            self._out.clear()
        else:
            self._append(f"\n{'─' * 52}\n\n")
        self._bar.setValue(0)

        models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        m      = self._model_sel.currentText()
        device = "cuda" if self._cuda_ok else "cpu"

        self._btn_go.setEnabled(False)
        self._btn_stop.setVisible(True)

        idx_label = f"[{self._batch_done + 1}/{self._batch_total}] " if self._batch_total > 1 else ""
        self._bar_label.setText(f"{idx_label}准备转录：{os.path.basename(self.file)}")

        self.worker = TranscribeWorker(
            file_path   = self.file,
            model_path  = os.path.join(models_dir, m),
            device      = device,
            use_vad     = self._vad.isChecked(),
            language    = self._lang.currentText(),
            beam_size   = self._beam.value(),
            diarize     = self._diarize.isChecked(),
            n_speakers  = self._n_spk.value(),
        )
        self.worker.progress_sig.connect(self._on_progress)
        self.worker.segment_sig.connect(self._append)
        self.worker.finished_sig.connect(self._done)
        self.worker.start()

    def _stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self._queue.clear()
            self._update_queue_ui()

    def _append(self, line):
        sb = self._out.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 4
        cur = QTextCursor(self._out.document())
        cur.movePosition(QTextCursor.End)
        cur.insertText(line)
        if at_bottom:
            sb.setValue(sb.maximum())

    def _on_progress(self, val, msg):
        self._bar.setValue(int(val))
        idx_label = f"[{self._batch_done + 1}/{self._batch_total}] " if self._batch_total > 1 else ""
        self._bar_label.setText(idx_label + msg)
        self.setWindowTitle(f"转录中  {int(val)}%  —  {msg}")

    def _done(self, text, success):
        if not success:
            self._bar.setValue(self._bar.value())
            self._bar_label.setText(f"转录失败：{os.path.basename(self.file)}")
            self.setWindowTitle("AI 语音转文字")
            self._btn_go.setEnabled(True)
            self._btn_stop.setVisible(False)
            self._queue.clear()
            self._update_queue_ui()
            self._drop.set_idle()
            return

        # 自动保存
        saved_path = self._save_to_transcripts(text, self.file)
        self._batch_done += 1

        if saved_path:
            self._bar_label.setText(
                f"已保存：{os.path.basename(saved_path)}"
                + (f"  ({self._batch_done}/{self._batch_total})" if self._batch_total > 1 else "")
            )
        else:
            self._bar_label.setText("转录完成（保存失败，请检查 transcripts 文件夹权限）")

        self._bar.setValue(100)

        # 移除队列中已完成的文件，继续下一个
        if self._queue:
            self._queue.pop(0)
        self._process_next()

    # ── 保存 ─────────────────────────────────────────────
    def _save_to_transcripts(self, text: str, source_file: str) -> str:
        """保存到 transcripts 文件夹，返回保存路径，失败返回空字符串。"""
        try:
            os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)
            audio_name = os.path.splitext(os.path.basename(source_file))[0] if source_file else "未知"
            timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename   = f"{audio_name}_{timestamp}.docx"
            path       = os.path.join(TRANSCRIPTS_DIR, filename)

            doc = Document()
            doc.add_heading("转录内容", 0)
            doc.add_paragraph(f"源文件：{source_file}")
            doc.add_paragraph(f"时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            doc.add_paragraph("")
            doc.add_paragraph(text)
            doc.save(path)
            return path
        except Exception as e:
            print(f"保存失败：{e}")
            return ""

    def _open_transcripts_dir(self):
        os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)
        os.startfile(TRANSCRIPTS_DIR)

    def _copy(self):
        t = self._out.toPlainText()
        if t.strip():
            QApplication.clipboard().setText(t)
            self._bar_label.setText("已复制到剪贴板")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    w = SpeechToTextApp()
    w.show()
    sys.exit(app.exec_())
