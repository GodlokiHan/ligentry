"""ligentry desktop application (Qt)."""
from __future__ import annotations

import json
import re
import shutil
import sys
import time
from pathlib import Path

import psutil
from PySide6.QtCore import QProcess, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSpinBox,
    QSplitter, QStyle, QTableWidget, QTableWidgetItem, QTabWidget, QToolBar,
    QVBoxLayout, QWidget,
)

from ligentry.core.model_manager import get_model_status
from ligentry.gui import help_menu, runio
from ligentry.gui.models_dialog import AIModelsDialog
from ligentry.gui.pkpd_window import PKPDWindow
from ligentry.gui.theme import apply_theme
from ligentry.gui.viewer import MolViewer
from ligentry.plugins.ligand_prep import DEFAULT_PH

_PROGRESS_RE = re.compile(r"\[(\d+)/(\d+)\]")  # "[3/20] name" from the docking log

COL_RANK, COL_NAME, COL_AI, COL_PKD, COL_SCORE, COL_ISO, COL_STATUS, COL_NOTES = range(8)
HEADERS = [
    "Rank", "Name", "AI Score", "Pred pKd", "Vina (kcal/mol)", "Isomers", "Status", "Notes",
]
MAX_RECENT = 8
MAX_TABLE_ROWS = 1000  # keep Qt snappy on 50k-ligand runs while results.csv holds all rows


def fmt_time(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.resize(1460, 860)
        self.proc: QProcess | None = None  # docking runs in its own process (ligentry.gui.job)
        self._buffer = ""  # partial output line from the job
        self._last_error = ""
        self.workdir = Path("runs/gui")
        self.pdb_id = ""
        self.rows: list[dict] = []  # table row i <-> self.rows[i]
        self.smiles_file: str = ""
        self.dirty = False
        self.running = False
        self.stop_requested = False
        self._populating = False

        # run-state used by the timers
        self.t_start: float | None = None
        self.t_first_ligand: float | None = None
        self.completed = 0
        self.total = 0
        self.failed = False

        # ---- Target & Ligands card --------------------------------------------
        self.pdb_edit = QLineEdit("1HSG")
        self.chembl_edit = QLineEdit("CHEMBL243")
        self.n_spin = QSpinBox()
        self.n_spin.setRange(1, 100_000)
        self.n_spin.setValue(5)

        self.smiles_edit = QPlainTextEdit()
        self.smiles_edit.setPlaceholderText(
            "Or paste ligands, one per line: SMILES [name]\n"
            "(used when ChEMBL target and Library file are empty)"
        )
        self.smiles_edit.setMaximumHeight(85)

        self.lib_file_label = QLabel("None")
        self.lib_file_label.setWordWrap(True)
        self.load_lib_btn = QPushButton("Load .smi / .csv...")
        self.load_lib_btn.setToolTip(
            "Load a large ligand library file (up to 100,000 molecules) directly from disk"
        )
        self.clear_lib_btn = QPushButton("Clear")
        self.clear_lib_btn.setEnabled(False)
        self.load_lib_btn.clicked.connect(self._choose_library_file)
        self.clear_lib_btn.clicked.connect(self._clear_library_file)
        lib_row = QHBoxLayout()
        lib_row.addWidget(self.lib_file_label, 1)
        lib_row.addWidget(self.load_lib_btn)
        lib_row.addWidget(self.clear_lib_btn)

        target_box = QGroupBox("Target && Ligands")
        target_form = QFormLayout(target_box)
        target_form.addRow("PDB ID (bound ligand)", self.pdb_edit)
        target_form.addRow("ChEMBL target", self.chembl_edit)
        target_form.addRow("Library file", lib_row)
        target_form.addRow("Max ligands", self.n_spin)
        target_form.addRow("Ligand SMILES", self.smiles_edit)

        # ---- Chemistry & Receptor card ----------------------------------------
        self.protonate_check = QCheckBox("Protonate at pH")
        self.protonate_check.setChecked(True)
        self.protonate_check.setToolTip(
            "Adjust ionizable ligand groups to the dominant protonation state at target pH"
        )
        self.ph_spin = QDoubleSpinBox()
        self.ph_spin.setRange(0.0, 14.0)
        self.ph_spin.setSingleStep(0.1)
        self.ph_spin.setDecimals(1)
        self.ph_spin.setValue(DEFAULT_PH)
        self.protonate_check.toggled.connect(self.ph_spin.setEnabled)

        ph_row = QHBoxLayout()
        ph_row.addWidget(self.protonate_check)
        ph_row.addWidget(self.ph_spin)
        ph_row.addStretch(1)

        self.tautomers_check = QCheckBox("Enumerate tautomers")
        self.tautomers_check.setChecked(False)
        self.tautomers_check.setToolTip(
            "Generate tautomers per ligand before 3D embedding (capped by Max isomers)"
        )

        self.keep_waters_check = QCheckBox("Keep pocket waters (<= 5 A)")
        self.keep_waters_check.setChecked(False)
        self.keep_waters_check.setToolTip(
            "Retain conserved water molecules within 5 A of the native ligand"
        )

        self.keep_metals_check = QCheckBox("Keep metal ions (ZN, MG, FE, ...)")
        self.keep_metals_check.setChecked(False)
        self.keep_metals_check.setToolTip(
            "Retain catalytic or structural metal ions in the receptor"
        )

        self.keep_hetatms_edit = QLineEdit()
        self.keep_hetatms_edit.setPlaceholderText("e.g. HEM, A:HOH:301")
        self.keep_hetatms_edit.setToolTip(
            "Comma- or space-separated HETATM residue names or CHAIN:RESNAME[:RESSEQ] selectors"
        )

        chem_box = QGroupBox("Chemistry && Receptor")
        chem_form = QFormLayout(chem_box)
        chem_form.addRow("Protonation", ph_row)
        chem_form.addRow("Tautomers", self.tautomers_check)
        chem_form.addRow("Waters", self.keep_waters_check)
        chem_form.addRow("Metals", self.keep_metals_check)
        chem_form.addRow("Keep HETATMs", self.keep_hetatms_edit)

        # ---- Docking & AI Settings card ---------------------------------------
        self.engine_combo = QComboBox()
        self.engine_combo.addItem("Auto (GPU Uni-Dock if installed, else CPU Vina)", "auto")
        self.engine_combo.addItem("Uni-Dock (NVIDIA GPU batch)", "unidock")
        self.engine_combo.addItem("AutoDock Vina (CPU)", "vina")

        self.exh_spin = QSpinBox()
        self.exh_spin.setRange(1, 64)
        self.exh_spin.setValue(8)
        self.stereo_check = QCheckBox("Enumerate unspecified stereoisomers")
        self.stereo_check.setChecked(True)
        self.stereo_check.setToolTip(
            "Ligands whose SMILES leave stereocentres or double bonds unspecified are "
            "docked as every isomer (up to the cap) and the best-scoring one is kept."
        )
        self.iso_spin = QSpinBox()
        self.iso_spin.setRange(1, 64)
        self.iso_spin.setValue(8)
        self.iso_spin.setToolTip("Most isomers docked per ligand; more are sampled at random.")
        self.stereo_check.toggled.connect(self.iso_spin.setEnabled)

        self.rescore_check = QCheckBox("Re-rank poses with AI neural rescorer")
        self.rescore_check.setChecked(True)
        self.rescore_check.setToolTip(
            "Re-ranks docked poses using the neural interaction network. "
            "Runs on CPU by default, or on your NVIDIA GPU if the optional GPU pack is installed."
        )
        self.device_combo = QComboBox()
        self.device_combo.addItem("Auto (GPU if installed, else CPU)", "auto")
        self.device_combo.addItem("CPU only", "cpu")
        self.rescore_check.toggled.connect(self.device_combo.setEnabled)

        self.out_edit = QLineEdit("runs/gui")

        settings_box = QGroupBox("Docking && AI Settings")
        settings_form = QFormLayout(settings_box)
        settings_form.addRow("Docking engine", self.engine_combo)
        settings_form.addRow("Exhaustiveness", self.exh_spin)
        settings_form.addRow("Stereoisomers", self.stereo_check)
        settings_form.addRow("Max isomers", self.iso_spin)
        settings_form.addRow("AI rescoring", self.rescore_check)
        settings_form.addRow("AI device", self.device_combo)
        settings_form.addRow("Output folder", self.out_edit)

        # ---- Run controls & progress ------------------------------------------
        self.run_btn = QPushButton("Run docking")
        self.run_btn.setProperty("variant", "primary")
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setProperty("variant", "danger")
        self.stop_btn.setToolTip(
            "Finish the current docking batch/step, keep the results so far and stop"
        )
        self.stop_btn.setEnabled(False)

        buttons = QHBoxLayout()
        buttons.addWidget(self.run_btn, 3)
        buttons.addWidget(self.stop_btn, 1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("%v / %m ligands")
        self.progress.setAlignment(Qt.AlignCenter)

        self.elapsed_label = QLabel("Elapsed 00:00")
        self.remaining_label = QLabel("Remaining -")
        times = QHBoxLayout()
        times.addWidget(self.elapsed_label)
        times.addStretch(1)
        times.addWidget(self.remaining_label)

        self.cpu_bar = QProgressBar()
        self.cpu_bar.setRange(0, 100)
        self.cpu_bar.setFormat("CPU %p%")
        self.cpu_bar.setAlignment(Qt.AlignCenter)

        # ---- Results table & log ----------------------------------------------
        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )
        header = self.table.horizontalHeader()
        header.setStretchLastSection(True)
        for col in (COL_NAME, COL_AI, COL_PKD, COL_SCORE):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setMaximumHeight(130)

        # Scrollable config cards on top, pinned run controls at the bottom
        sidebar_content = QWidget()
        sidebar_lay = QVBoxLayout(sidebar_content)
        sidebar_lay.setContentsMargins(6, 6, 6, 6)
        sidebar_lay.addWidget(target_box)
        sidebar_lay.addWidget(chem_box)
        sidebar_lay.addWidget(settings_box)
        sidebar_lay.addStretch(1)

        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sidebar_scroll.setWidget(sidebar_content)

        pinned_controls = QWidget()
        pinned_lay = QVBoxLayout(pinned_controls)
        pinned_lay.setContentsMargins(6, 6, 6, 6)
        pinned_lay.addLayout(buttons)
        pinned_lay.addWidget(self.progress)
        pinned_lay.addLayout(times)
        pinned_lay.addWidget(self.cpu_bar)

        sidebar = QWidget()
        sidebar_outer = QVBoxLayout(sidebar)
        sidebar_outer.setContentsMargins(0, 0, 0, 0)
        sidebar_outer.setSpacing(0)
        sidebar_outer.addWidget(sidebar_scroll, 1)
        sidebar_outer.addWidget(pinned_controls, 0)
        sidebar.setMinimumWidth(420)

        # Right side: 3D viewer on top, results table + log below
        self.viewer = MolViewer(self)

        bottom_panel = QWidget()
        bottom_lay = QVBoxLayout(bottom_panel)
        bottom_lay.setContentsMargins(4, 4, 4, 4)
        bottom_lay.addWidget(self.table, 1)
        bottom_lay.addWidget(self.log)

        right_splitter = QSplitter(Qt.Orientation.Vertical)
        right_splitter.addWidget(self.viewer)
        right_splitter.addWidget(bottom_panel)
        right_splitter.setStretchFactor(0, 3)
        right_splitter.setStretchFactor(1, 2)

        docking_splitter = QSplitter(Qt.Orientation.Horizontal)
        docking_splitter.addWidget(sidebar)
        docking_splitter.addWidget(right_splitter)
        docking_splitter.setStretchFactor(0, 0)
        docking_splitter.setStretchFactor(1, 1)

        # ---- Workspace Tabs (Docking + embedded PK/PD Simulator) --------------
        self.pkpd_window = PKPDWindow(self, embedded=True)
        self.workspace_tabs = QTabWidget()
        self.workspace_tabs.setDocumentMode(True)
        self.workspace_tabs.addTab(docking_splitter, "Molecular Docking")
        self.workspace_tabs.addTab(self.pkpd_window, "PK/PD Simulator")
        self.setCentralWidget(self.workspace_tabs)

        self._build_actions()
        self._build_menus_and_toolbar()

        self.ai_badge = QLabel()
        self.ai_badge.setProperty("role", "badge")
        self.statusBar().addPermanentWidget(self.ai_badge)
        self._refresh_badges()
        self.statusBar().showMessage("Ready")

        self.run_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.table.itemSelectionChanged.connect(self.on_selection_changed)
        self.table.itemChanged.connect(self.on_item_changed)

        psutil.cpu_percent(interval=None)
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

        self.update_title()
        self.update_actions()

    # ---- library file picker ----------------------------------------------

    def _choose_library_file(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Select ligand library file",
            str(Path.home()),
            "Molecule Lists (*.smi *.smiles *.csv *.tsv *.txt);;All files (*)",
        )
        if not chosen:
            return
        self.smiles_file = chosen
        self.lib_file_label.setText(Path(chosen).name)
        self.lib_file_label.setToolTip(chosen)
        self.clear_lib_btn.setEnabled(True)
        if self.chembl_edit.text().strip() == "CHEMBL243":
            self.chembl_edit.clear()

    def _clear_library_file(self) -> None:
        self.smiles_file = ""
        self.lib_file_label.setText("None")
        self.lib_file_label.setToolTip("")
        self.clear_lib_btn.setEnabled(False)

    # ---- actions, menus, toolbar -----------------------------------------

    def _action(self, text, slot, shortcut=None, icon=None, tip="", checkable=False):
        action = QAction(text, self)
        if icon is not None:
            action.setIcon(self.style().standardIcon(icon))
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        if tip:
            action.setStatusTip(tip)
            action.setToolTip(f"{text}: {tip}")
        action.setCheckable(checkable)
        if checkable:
            action.toggled.connect(slot)
        else:
            action.triggered.connect(lambda _checked=False, s=slot: s())
        return action

    def _build_actions(self) -> None:
        S = QStyle.StandardPixmap
        self.act_new = self._action(
            "New run", self.new_run, "Ctrl+N", S.SP_FileIcon, "Clear the results and start fresh"
        )
        self.act_open = self._action(
            "Open run...", self.open_run, "Ctrl+O", S.SP_DirOpenIcon,
            "Load a finished run folder without docking again",
        )
        self.act_save = self._action(
            "Save", self.save, "Ctrl+S", S.SP_DialogSaveButton,
            "Write the results (with your notes) back to the run folder",
        )
        self.act_save_as = self._action(
            "Save as...", self.save_as, "Ctrl+Shift+S", S.SP_DriveHDIcon,
            "Copy the whole run folder to a new place and continue there",
        )
        self.act_export = self._action(
            "Export CSV...", self.export_csv, "Ctrl+E", S.SP_ArrowDown,
            "Write the table to a CSV file anywhere",
        )
        self.act_quit = self._action("Quit", self.close, "Ctrl+Q", S.SP_DialogCloseButton)

        self.act_copy_smiles = self._action(
            "Copy SMILES", self.copy_smiles, "Ctrl+Shift+C", S.SP_FileLinkIcon,
            "Copy the selected ligand's SMILES (best isomer) to the clipboard",
        )
        self.act_edit_note = self._action(
            "Edit note", self.edit_note, "F2", S.SP_FileDialogDetailedView,
            "Edit the note of the selected ligand",
        )
        self.act_remove = self._action(
            "Remove ligand", self.remove_selected, "Ctrl+Backspace", S.SP_TrashIcon,
            "Remove the selected ligand from the results table (files stay on disk)",
        )

        self.act_run = self._action(
            "Run docking", self.start, "Ctrl+R", S.SP_MediaPlay,
            "Start docking with the form settings",
        )
        self.act_stop = self._action(
            "Stop", self.stop, "Ctrl+.", S.SP_MediaStop,
            "Finish the current docking step, keep the results so far and stop",
        )

        self.act_show_log = self._action(
            "Show log", self.toggle_log, None, None, "Show or hide the log box", checkable=True
        )
        self.act_show_log.setChecked(True)
        self.act_reset_view = self._action(
            "Reset 3D view", self.show_selected, None, S.SP_BrowserReload,
            "Re-centre the 3D view on the selected ligand",
        )
        self.act_pkpd = self._action(
            "PK/PD simulator", self.open_pkpd, "Ctrl+Shift+P", S.SP_ComputerIcon,
            "Switch to the pharmacokinetics / pharmacodynamics simulator tab",
        )
        self.act_ai_models = self._action(
            "AI pose rescorer models...", self.open_ai_models, "Ctrl+Shift+M",
            S.SP_DriveNetIcon,
            "Inspect active AI rescorer tier or download the optional GPU model pack",
        )

    def _build_menus_and_toolbar(self) -> None:
        menubar = self.menuBar()
        menubar.setNativeMenuBar(False)

        file_menu = menubar.addMenu("&File")
        file_menu.addAction(self.act_new)
        file_menu.addAction(self.act_open)
        self.recent_menu = file_menu.addMenu("Open &recent")
        self.recent_menu.aboutToShow.connect(self._rebuild_recent_menu)
        file_menu.addSeparator()
        file_menu.addAction(self.act_save)
        file_menu.addAction(self.act_save_as)
        file_menu.addAction(self.act_export)
        file_menu.addSeparator()
        file_menu.addAction(self.act_quit)

        edit_menu = menubar.addMenu("&Edit")
        edit_menu.addAction(self.act_edit_note)
        edit_menu.addAction(self.act_copy_smiles)
        edit_menu.addSeparator()
        edit_menu.addAction(self.act_remove)

        run_menu = menubar.addMenu("&Run")
        run_menu.addAction(self.act_run)
        run_menu.addAction(self.act_stop)

        view_menu = menubar.addMenu("&View")
        view_menu.addAction(self.act_show_log)
        view_menu.addAction(self.act_reset_view)

        tools_menu = menubar.addMenu("&Tools")
        tools_menu.addAction(self.act_pkpd)
        tools_menu.addAction(self.act_ai_models)

        help_menu.add_help_menu(self, "docking-overview", about=self.about)

        bar = QToolBar("Main toolbar", self)
        bar.setMovable(False)
        bar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        for action in (self.act_new, self.act_open, self.act_save, self.act_save_as):
            bar.addAction(action)
        bar.addSeparator()
        bar.addAction(self.act_run)
        bar.addAction(self.act_stop)
        bar.addSeparator()
        for action in (self.act_edit_note, self.act_copy_smiles, self.act_remove, self.act_export):
            bar.addAction(action)
        bar.addSeparator()
        bar.addAction(self.act_reset_view)
        bar.addSeparator()
        bar.addAction(self.act_pkpd)
        bar.addAction(self.act_ai_models)
        bar.addSeparator()
        bar.addAction(self.act_help)
        self.addToolBar(bar)

    def _refresh_badges(self) -> None:
        st = get_model_status(prefer_gpu=True)
        gpu_dock = "Uni-Dock GPU" if shutil.which("unidock") else "Vina CPU"
        ai_txt = f"AI: {st.active_tier.upper()}" if st.model_path else "AI: n/a"
        self.ai_badge.setText(f"Engine: {gpu_dock} | {ai_txt}")

    def open_ai_models(self) -> None:
        dlg = AIModelsDialog(self)
        dlg.exec()
        self._refresh_badges()

    def open_pkpd(self) -> None:
        self.workspace_tabs.setCurrentWidget(self.pkpd_window)

    def update_actions(self) -> None:
        has_rows = bool(self.rows)
        selected = 0 <= self.table.currentRow() < len(self.rows)
        idle = not self.running
        self.act_new.setEnabled(idle)
        self.act_open.setEnabled(idle)
        self.recent_menu.setEnabled(idle)
        self.act_run.setEnabled(idle)
        self.run_btn.setEnabled(idle)
        can_stop = self.running and not self.stop_requested
        self.act_stop.setEnabled(can_stop)
        self.stop_btn.setEnabled(can_stop)
        self.act_save.setEnabled(idle and has_rows)
        self.act_save_as.setEnabled(idle and has_rows)
        self.act_export.setEnabled(has_rows)
        self.act_copy_smiles.setEnabled(selected)
        self.act_edit_note.setEnabled(selected and idle)
        self.act_remove.setEnabled(selected and idle)
        self.act_reset_view.setEnabled(selected)

    def update_title(self) -> None:
        if self.rows:
            self.setWindowTitle(f"ligentry - {self.workdir}{' *' if self.dirty else ''}")
        else:
            self.setWindowTitle("ligentry")

    def set_dirty(self, flag: bool) -> None:
        self.dirty = flag
        self.update_title()

    # ---- recent folders ---------------------------------------------------

    @staticmethod
    def _settings() -> QSettings:
        return QSettings("ligentry", "ligentry")

    def _recent(self) -> list[str]:
        value = self._settings().value("recent_runs", [])
        if isinstance(value, str):
            value = [value]
        return [v for v in (value or []) if isinstance(v, str)]

    def _add_recent(self, folder: Path) -> None:
        folder_s = str(Path(folder).resolve())
        items = [folder_s] + [r for r in self._recent() if r != folder_s]
        self._settings().setValue("recent_runs", items[:MAX_RECENT])

    def _rebuild_recent_menu(self) -> None:
        self.recent_menu.clear()
        items = [r for r in self._recent() if Path(r).is_dir()]
        if not items:
            self.recent_menu.addAction("(none)").setEnabled(False)
            return
        for item in items:
            action = self.recent_menu.addAction(item)
            action.triggered.connect(lambda _c=False, p=item: self.open_run(Path(p)))

    # ---- table <-> rows ---------------------------------------------------

    @staticmethod
    def _fmt_float(val, fmt: str) -> str:
        if val is None or val == "":
            return "n/a"
        try:
            return format(float(val), fmt)
        except (TypeError, ValueError):
            return str(val)

    def refresh_table(self, select: int | None = None) -> None:
        self._populating = True
        shown = self.rows[:MAX_TABLE_ROWS]
        try:
            self.table.setRowCount(len(shown))
            read_only = Qt.ItemIsSelectable | Qt.ItemIsEnabled
            for i, row in enumerate(shown):
                values = {
                    COL_RANK: str(i + 1),
                    COL_NAME: row.get("name", ""),
                    COL_AI: self._fmt_float(row.get("ai_pose_score"), ".3f"),
                    COL_PKD: self._fmt_float(row.get("pred_pkd"), ".2f"),
                    COL_SCORE: self._fmt_float(row.get("vina_score_kcal_mol"), ".2f"),
                    COL_ISO: str(row.get("n_isomers", 1)),
                    COL_STATUS: row.get("status", ""),
                    COL_NOTES: row.get("notes", ""),
                }
                for col, text in values.items():
                    item = QTableWidgetItem(text)
                    if col != COL_NOTES:
                        item.setFlags(read_only)
                    self.table.setItem(i, col, item)
        finally:
            self._populating = False
        if len(self.rows) > MAX_TABLE_ROWS:
            self.statusBar().showMessage(
                f"Showing top {MAX_TABLE_ROWS:,} of {len(self.rows):,} ligands "
                f"(all ranked results saved in results.csv)"
            )
        if select is not None and 0 <= select < len(shown):
            self.table.selectRow(select)
        self.update_actions()
        self.update_title()

    def on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._populating or item.column() != COL_NOTES:
            return
        if 0 <= item.row() < len(self.rows):
            self.rows[item.row()]["notes"] = item.text()
            self.set_dirty(True)

    def on_selection_changed(self) -> None:
        self.update_actions()
        self.show_selected()

    def _selected_index(self) -> int | None:
        row = self.table.currentRow()
        return row if 0 <= row < len(self.rows) else None

    # ---- file actions -----------------------------------------------------

    def maybe_save(self) -> bool:
        """True if it is fine to discard/replace the current results."""
        if not self.dirty:
            return True
        answer = QMessageBox.question(
            self, "ligentry", "You have unsaved changes to the results. Save them first?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save,
        )
        if answer == QMessageBox.Save:
            return self.save()
        return answer == QMessageBox.Discard

    def new_run(self) -> None:
        if self.running or not self.maybe_save():
            return
        self.workspace_tabs.setCurrentIndex(0)
        self.rows = []
        self.refresh_table()
        self.viewer.clear()
        self.log.clear()
        self.workdir = Path(self.out_edit.text().strip() or "runs/gui")
        self.set_dirty(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.elapsed_label.setText("Elapsed 00:00")
        self.remaining_label.setText("Remaining -")
        self.statusBar().showMessage("New run: fill in the form and press Run docking")

    def open_run(self, folder: Path | None = None) -> None:
        if self.running or not self.maybe_save():
            return
        if folder is None:
            start = self.workdir.parent if self.workdir.parent.is_dir() else Path.cwd()
            chosen = QFileDialog.getExistingDirectory(self, "Open run folder", str(start))
            if not chosen:
                return
            folder = Path(chosen)
        try:
            pdb_id, rows = runio.load_run(folder)
        except (runio.RunFolderError, OSError) as exc:
            QMessageBox.warning(self, "ligentry", str(exc))
            return

        self.workspace_tabs.setCurrentIndex(0)
        self.workdir = Path(folder)
        self.pdb_id = pdb_id
        self.rows = rows
        if pdb_id:
            self.pdb_edit.setText(pdb_id)
        self.out_edit.setText(str(folder))
        self.log.clear()
        self.log.appendPlainText(f"Loaded {len(rows)} ligands from {folder / 'results.csv'}")
        if not pdb_id:
            self.log.appendPlainText("No *_protein.pdb in this folder: the 3D viewer is unavailable.")
        self.viewer.clear()
        self.progress.setRange(0, max(len(rows), 1))
        self.progress.setValue(len(rows))
        self.elapsed_label.setText("Opened from disk")
        self.remaining_label.setText("Done")
        self.set_dirty(False)
        self.refresh_table(select=0 if rows else None)
        self._add_recent(folder)
        if len(rows) <= MAX_TABLE_ROWS:
            self.statusBar().showMessage(f"Opened {folder}")

    def save(self) -> bool:
        if not self.rows:
            return True
        try:
            path = runio.save_results(self.workdir, self.rows)
        except (runio.RunFolderError, OSError) as exc:
            QMessageBox.critical(self, "ligentry", f"Could not save: {exc}")
            return False
        self.set_dirty(False)
        self.statusBar().showMessage(f"Saved {path}")
        return True

    def save_as(self) -> bool:
        if not self.rows:
            return False
        suggestion = self.workdir.parent / f"{self.workdir.name}_copy"
        chosen, _ = QFileDialog.getSaveFileName(
            self, "Save run as (creates a new folder)", str(suggestion)
        )
        if not chosen:
            return False
        dest = Path(chosen)
        try:
            runio.copy_run(self.workdir, dest)
            runio.save_results(dest, self.rows)
        except (runio.RunFolderError, OSError) as exc:
            QMessageBox.critical(self, "ligentry", f"Could not save as: {exc}")
            return False
        self.workdir = dest
        self.out_edit.setText(str(dest))
        self.set_dirty(False)
        self._add_recent(dest)
        self.statusBar().showMessage(f"Saved run to {dest}")
        return True

    def export_csv(self) -> None:
        if not self.rows:
            return
        chosen, _ = QFileDialog.getSaveFileName(
            self, "Export results as CSV", str(self.workdir / "results_export.csv"),
            "CSV files (*.csv)",
        )
        if not chosen:
            return
        try:
            path = runio.export_csv(Path(chosen), self.rows)
        except OSError as exc:
            QMessageBox.critical(self, "ligentry", f"Could not export: {exc}")
            return
        self.statusBar().showMessage(f"Exported {path}")

    # ---- edit actions -----------------------------------------------------

    def copy_smiles(self) -> None:
        idx = self._selected_index()
        if idx is None:
            return
        row = self.rows[idx]
        smiles = row.get("best_isomer_smiles") or row.get("smiles") or ""
        QApplication.clipboard().setText(smiles)
        self.statusBar().showMessage(f"Copied SMILES of {row.get('name', '')}")

    def edit_note(self) -> None:
        idx = self._selected_index()
        if idx is None:
            return
        item = self.table.item(idx, COL_NOTES)
        if item is not None:
            self.table.setCurrentItem(item)
            self.table.editItem(item)

    def remove_selected(self) -> None:
        idx = self._selected_index()
        if idx is None:
            return
        name = self.rows[idx].get("name", "")
        answer = QMessageBox.question(
            self, "ligentry",
            f"Remove '{name}' from the results table?\n"
            "Its pose file stays on disk; Save rewrites results.csv without it.",
        )
        if answer != QMessageBox.Yes:
            return
        del self.rows[idx]
        self.set_dirty(True)
        self.refresh_table(select=min(idx, len(self.rows) - 1))
        if not self.rows:
            self.viewer.clear()

    # ---- view / help ------------------------------------------------------

    def toggle_log(self, visible: bool) -> None:
        self.log.setVisible(visible)

    def about(self) -> None:
        QMessageBox.about(
            self, "About ligentry",
            "ligentry: an open-source platform for molecular docking, AI pose rescoring, "
            "and PK/PD simulation.\n\nDocking engines: AutoDock Vina & Uni-Dock (GPU) "
            "+ ONNX neural pose rescorer. Chemistry: pure Python + RDKit.",
        )

    def closeEvent(self, event) -> None:
        if self.running:
            QMessageBox.information(
                self, "ligentry", "Docking is still running. Wait for it to finish before closing."
            )
            event.ignore()
            return
        if not self.maybe_save():
            event.ignore()
            return
        self.timer.stop()
        help_menu.close_help()
        self.viewer.shutdown()
        event.accept()

    # ---- run control ------------------------------------------------------

    def start(self) -> None:
        if self.running:
            return
        self.workspace_tabs.setCurrentIndex(0)
        pdb_id = self.pdb_edit.text().strip().upper()
        chembl = self.chembl_edit.text().strip()
        smiles_text = self.smiles_edit.toPlainText()
        if len(pdb_id) != 4:
            QMessageBox.warning(self, "ligentry", "Enter a 4-character PDB ID.")
            return
        if not chembl and not self.smiles_file and not smiles_text.strip():
            QMessageBox.warning(
                self, "ligentry", "Enter a ChEMBL target, load a library file, or paste SMILES."
            )
            return
        if not self.maybe_save():
            return

        self.pdb_id = pdb_id
        self.workdir = Path(self.out_edit.text().strip() or "runs/gui")
        self.rows = []
        self.refresh_table()
        self.set_dirty(False)
        self.log.clear()
        self.running = True
        self.stop_requested = False
        self.update_actions()

        self.t_start = time.time()
        self.t_first_ligand = None
        self.completed = 0
        self.total = 0
        self.failed = False
        self.progress.setRange(0, 0)
        self.elapsed_label.setText("Elapsed 00:00")
        self.remaining_label.setText("Setting up ...")

        if not self._launch_job(chembl, smiles_text):
            self.running = False
            self.t_start = None
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.remaining_label.setText("Remaining -")
            self.update_actions()

    def _launch_job(self, chembl: str, smiles_text: str) -> bool:
        """Start docking in a separate process so the window never shares a GIL with Vina."""
        raw_het = self.keep_hetatms_edit.text().strip()
        keep_hetatms = [tok for tok in re.split(r"[\s,]+", raw_het) if tok] if raw_het else []
        spec = {
            "pdb_id": self.pdb_id,
            "chembl_target": chembl,
            "smiles_file": self.smiles_file,
            "smiles_text": "" if (chembl or self.smiles_file) else smiles_text,
            "n_ligands": self.n_spin.value(),
            "exhaustiveness": self.exh_spin.value(),
            "workdir": str(self.workdir.resolve()),
            "enumerate_stereo": self.stereo_check.isChecked(),
            "max_isomers": self.iso_spin.value(),
            "ph": self.ph_spin.value() if self.protonate_check.isChecked() else None,
            "enumerate_tautomers": self.tautomers_check.isChecked(),
            "keep_waters": self.keep_waters_check.isChecked(),
            "keep_metals": self.keep_metals_check.isChecked(),
            "keep_hetatms": keep_hetatms,
            "rescore": self.rescore_check.isChecked(),
            "rescore_device": self.device_combo.currentData(),
            "engine": self.engine_combo.currentData(),
        }
        try:
            self.workdir.mkdir(parents=True, exist_ok=True)
            (self.workdir / "STOP").unlink(missing_ok=True)
            job_path = self.workdir / "job.json"
            job_path.write_text(json.dumps(spec, indent=2))
        except OSError as exc:
            QMessageBox.critical(self, "ligentry", f"Could not prepare the run folder: {exc}")
            return False

        self._buffer = ""
        self._last_error = ""
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.on_proc_output)
        self.proc.finished.connect(self.on_proc_finished)
        self.proc.errorOccurred.connect(self.on_proc_error)
        self.proc.start(sys.executable, ["-u", "-m", "ligentry.gui.job", str(job_path)])
        return True

    def on_proc_output(self) -> None:
        if self.proc is None:
            return
        self._buffer += bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        *lines, self._buffer = self._buffer.split("\n")
        for line in lines:
            self._handle_line(line)

    def _handle_line(self, line: str) -> None:
        line = line.rstrip("\r")
        if not line.strip() or line.startswith("WARNING: At low exhaustiveness"):
            return
        if line.startswith("ERROR: "):
            self._last_error = line[len("ERROR: "):]
        self.on_log(line)

    def on_proc_finished(self, exit_code: int, exit_status) -> None:
        if self._buffer.strip():
            self._handle_line(self._buffer)
        self._buffer = ""
        crashed = exit_status == QProcess.ExitStatus.CrashExit
        if exit_code == 0 and not crashed:
            try:
                _pdb, rows = runio.load_run(self.workdir)
            except (runio.RunFolderError, OSError) as exc:
                self.on_failed(f"Docking finished but the results could not be read: {exc}")
            else:
                self.on_done(rows)
        else:
            self.on_failed(
                self._last_error
                or ("The docking process crashed." if crashed
                    else f"The docking process failed (exit code {exit_code}).")
            )
        self.on_finished()
        (self.workdir / "STOP").unlink(missing_ok=True)
        if self.proc is not None:
            self.proc.deleteLater()
            self.proc = None

    def on_proc_error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self.on_failed("Could not start the docking process.")
            self.on_finished()

    def stop(self) -> None:
        if not self.running or self.stop_requested or self.proc is None:
            return
        self.stop_requested = True
        try:
            (self.workdir / "STOP").write_text("stop\n")
        except OSError as exc:
            self.stop_requested = False
            QMessageBox.warning(self, "ligentry", f"Could not signal the job to stop: {exc}")
            return
        self.log.appendPlainText("Stop requested: finishing the current docking step ...")
        self.remaining_label.setText("Stopping ...")
        self.update_actions()

    def on_log(self, text: str) -> None:
        self.log.appendPlainText(text)
        match = _PROGRESS_RE.search(text)
        if not match:
            return
        index, total = int(match.group(1)), int(match.group(2))
        if self.t_first_ligand is None:
            self.t_first_ligand = time.time()
        self.total = total
        self.completed = index - 1
        self.progress.setRange(0, total)
        self.progress.setValue(self.completed)

    def on_failed(self, message: str) -> None:
        self.failed = True
        self.log.appendPlainText(f"FAILED: {message}")
        QMessageBox.critical(self, "ligentry", message)

    def on_finished(self) -> None:
        elapsed = time.time() - self.t_start if self.t_start else 0.0
        self.t_start = None
        self.running = False
        if self.failed:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.elapsed_label.setText(f"Elapsed {fmt_time(elapsed)}")
            self.remaining_label.setText("Stopped")
        elif self.stop_requested:
            self.progress.setRange(0, max(self.total, 1))
            self.progress.setValue(len(self.rows))
            self.elapsed_label.setText(f"Stopped after {fmt_time(elapsed)}")
            self.remaining_label.setText("Stopped: partial results kept")
        else:
            self.progress.setRange(0, max(self.total, 1))
            self.progress.setValue(max(self.total, 1))
            self.elapsed_label.setText(f"Total {fmt_time(elapsed)}")
            self.remaining_label.setText("Done")
        self.update_actions()

    def on_done(self, rows: list) -> None:
        self.rows = [dict(row, notes="") for row in rows]
        self.set_dirty(False)
        self.refresh_table(select=0 if self.rows else None)
        self._add_recent(self.workdir)
        label = "Stopped. Partial results" if self.stop_requested else "Done. Results"
        self.log.appendPlainText(f"{label}: {self.workdir / 'results.csv'}")

    # ---- timers -----------------------------------------------------------

    def tick(self) -> None:
        self.cpu_bar.setValue(int(psutil.cpu_percent(interval=None)))
        if self.t_start is None:
            return
        now = time.time()
        self.elapsed_label.setText(f"Elapsed {fmt_time(now - self.t_start)}")
        if self.t_first_ligand is None:
            self.remaining_label.setText("Setting up ...")
        elif self.completed < 1:
            self.remaining_label.setText("Remaining: estimating ...")
        else:
            per_ligand = (now - self.t_first_ligand) / self.completed
            remaining = per_ligand * (self.total - self.completed)
            self.remaining_label.setText(f"Remaining ~{fmt_time(remaining)}")

    # ---- viewer -----------------------------------------------------------

    def show_selected(self) -> None:
        idx = self._selected_index()
        if idx is None:
            return
        name = self.rows[idx].get("name", "")
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        pose = self.workdir / "poses" / f"{safe}.pdbqt"
        receptor = self.workdir / f"{self.pdb_id}_protein.pdb"
        if receptor.exists():
            self.viewer.show_complex(receptor, pose if pose.exists() else None)


def main() -> int:
    help_menu.prepare_application()  # before QApplication: the Help window's web browser needs it
    app = QApplication(sys.argv)
    apply_theme(app)
    help_menu.connect_shutdown(app)
    window = MainWindow()
    app.aboutToQuit.connect(window.viewer.shutdown)
    window.show()
    help_menu.schedule_guide(window)  # first launch only
    return app.exec()
