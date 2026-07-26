import os
import sys
import pickle
import numpy as np
from PyQt6.QtGui import QFont, QIcon

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QTextEdit, QLabel, QSpinBox, QMessageBox,
    QProgressBar, QFrame
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont

from build_database import main as build_db_main


import os

import ctypes  



def resource_path(relative_path):
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_TOKEN"] = "none"

DB_PATH = "database/vector_db.pkl"

DARK_STYLESHEET = """
QMainWindow {
    background-color: #121212;
}
QWidget {
    background-color: #121212;
    color: #E0E0E0;
    font-family: 'Segoe UI', Arial, sans-serif;
}
QFrame#card {
    background-color: #1E1E1E;
    border-radius: 10px;
    border: 1px solid #2C2C2C;
}
QLineEdit {
    background-color: #252526;
    border: 1px solid #3C3C3C;
    border-radius: 8px;
    padding: 8px 14px;
    color: #FFFFFF;
    font-size: 14px;
}
QLineEdit:focus {
    border: 1px solid #007ACC;
}
QPushButton {
    background-color: #007ACC;
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: bold;
    font-size: 13px;
}
QPushButton:hover {
    background-color: #0098FF;
}
QPushButton:pressed {
    background-color: #005A9E;
}
QPushButton#btn_secondary {
    background-color: #2D2D30;
    color: #CCCCCC;
    border: 1px solid #3E3E42;
}
QPushButton#btn_secondary:hover {
    background-color: #3E3E42;
    color: #FFFFFF;
}
QSpinBox {
    background-color: #252526;
    border: 1px solid #3C3C3C;
    border-radius: 8px;
    padding: 4px 8px;
    color: #FFFFFF;
    font-size: 13px;
}
QTextEdit {
    background-color: #1E1E1E;
    border: 1px solid #2C2C2C;
    border-radius: 8px;
    padding: 12px;
    color: #D4D4D4;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 13px;
}
QProgressBar {
    background-color: #252526;
    border: 1px solid #3C3C3C;
    border-radius: 5px;
    text-align: center;
    color: #FFFFFF;
}
QProgressBar::chunk {
    background-color: #007ACC;
    border-radius: 4px;
}
QLabel#status_bar {
    color: #888888;
    font-size: 12px;
}
"""


class IndexerThread(QThread):
    finished_signal = pyqtSignal(bool, str)

    def run(self):
        try:
            build_db_main()
            self.finished_signal.emit(True, "Database successfully indexed!")
        except Exception as e:
            self.finished_signal.emit(False, str(e))


class RAGSearchApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Smart Search Engine")
        self.resize(900, 700)

        # Подключаем иконку окна (укажи точное имя твоего файла)
        icon_path = "images/app_icon.png"  # или "app_icon.ico"
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        self.embedder = None
        self.vectors = None
        self.metadata = None

        self.setStyleSheet(DARK_STYLESHEET)
        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(16)
        main_layout.setContentsMargins(20, 20, 20, 20)

        header_card = QFrame()
        header_card.setObjectName("card")
        header_layout = QHBoxLayout(header_card)
        header_layout.setContentsMargins(16, 12, 16, 12)

        title_label = QLabel("⚡ Smart Search Engine")
        title_font = QFont("Segoe UI", 16)
        title_font.setBold(True)
        title_label.setFont(title_font)

        self.btn_reindex = QPushButton("Rebuild Index")
        self.btn_reindex.setObjectName("btn_secondary")
        self.btn_reindex.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reindex.clicked.connect(self.rebuild_database)

        header_layout.addWidget(title_label)
        header_layout.addStretch()
        header_layout.addWidget(self.btn_reindex)
        main_layout.addWidget(header_card)

        search_card = QFrame()
        search_card.setObjectName("card")
        search_layout = QHBoxLayout(search_card)
        search_layout.setContentsMargins(16, 12, 16, 12)
        search_layout.setSpacing(10)

        self.input_query = QLineEdit()
        self.input_query.setPlaceholderText(
            "Search documents by semantic meaning...")
        self.input_query.returnPressed.connect(self.run_search)

        spin_label = QLabel("Top:")
        spin_label.setStyleSheet("color: #AAAAAA; font-weight: bold;")

        self.spin_top_k = QSpinBox()
        self.spin_top_k.setRange(1, 10)
        self.spin_top_k.setValue(3)

        self.btn_search = QPushButton("Search")
        self.btn_search.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_search.clicked.connect(self.run_search)

        search_layout.addWidget(self.input_query, stretch=1)
        search_layout.addWidget(spin_label)
        search_layout.addWidget(self.spin_top_k)
        search_layout.addWidget(self.btn_search)
        main_layout.addWidget(search_card)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

        self.text_results = QTextEdit()
        self.text_results.setReadOnly(True)
        self.text_results.setText(
            "System ready. Enter query and press Search.")
        main_layout.addWidget(self.text_results, stretch=1)

        self.status_label = QLabel("Status: Idle")
        self.status_label.setObjectName("status_bar")
        main_layout.addWidget(self.status_label)

    def load_database_if_needed(self):
        if self.vectors is not None and self.metadata is not None:
            return True

        if not os.path.exists(DB_PATH):
            self.text_results.setText(
                "⚠️ Vector database not found.\n\nClick 'Rebuild Index' above to process files from ./data folder.")
            self.status_label.setText("Status: Database missing")
            return False

        try:
            self.status_label.setText("Status: Loading database vectors...")
            QApplication.processEvents()

            with open(DB_PATH, "rb") as f:
                database = pickle.load(f)

            self.metadata = database["metadata"]
            self.vectors = database["vectors"]
            return True
        except Exception as e:
            QMessageBox.critical(
                self, "Error", f"Failed to load database: {e}")
            self.status_label.setText("Status: Error loading database")
            return False

    def load_model_if_needed(self):
        if self.embedder is not None:
            return True

        try:
            self.status_label.setText("Status: Loading AI search model...")
            QApplication.processEvents()

            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer(
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
            return True
        except Exception as e:
            QMessageBox.critical(
                self, "Error", f"Failed to load search model: {e}")
            self.status_label.setText("Status: Error loading model")
            return False

    def run_search(self):
        query = self.input_query.text().strip()
        if not query:
            return

        if not self.load_database_if_needed():
            return

        if not self.load_model_if_needed():
            return

        self.status_label.setText("Status: Searching...")
        QApplication.processEvents()

        top_k = self.spin_top_k.value()

        query_vector = self.embedder.encode(query, convert_to_numpy=True)
        norm = np.linalg.norm(query_vector)
        if norm > 0:
            query_vector = query_vector / norm

        scores = np.dot(self.vectors, query_vector)
        top_indices = np.argsort(scores)[::-1][:top_k]

        output = f"SEARCH RESULTS FOR: '{query}'\n"
        output += "=" * 70 + "\n\n"

        for i, idx in enumerate(top_indices, 1):
            confidence = float(scores[idx]) * 100
            source = self.metadata[idx]["source"]
            section = self.metadata[idx]["section"]
            text = self.metadata[idx]["text"]

            output += f"[{i}] Match: {confidence:.1f}% | File: {source} ({section})\n"
            output += f"Text:\n{text}\n"
            output += "-" * 70 + "\n\n"

        self.text_results.setText(output)
        self.status_label.setText(f"Status: Found top {top_k} matches")

    def rebuild_database(self):
        self.btn_reindex.setEnabled(False)
        self.btn_search.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.status_label.setText(
            "Status: Building database from ./data files...")

        self.thread = IndexerThread()
        self.thread.finished_signal.connect(self.on_indexing_finished)
        self.thread.start()

    def on_indexing_finished(self, success, message):
        self.progress_bar.setVisible(False)
        self.btn_reindex.setEnabled(True)
        self.btn_search.setEnabled(True)

        if success:
            QMessageBox.information(self, "Success", message)
            self.vectors = None
            self.metadata = None
            self.load_database_if_needed()
            self.status_label.setText(
                "Status: Database reindexed successfully")
        else:
            QMessageBox.critical(self, "Indexing Error", message)
            self.status_label.setText("Status: Indexing failed")


def main():
    myappid = 'mycompany.myproduct.subproduct.version' 
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)

    app = QApplication(sys.argv)
    window = RAGSearchApp()
    window.show()
    sys.exit(app.exec())

    app = QApplication(sys.argv)
    window = RAGSearchApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
