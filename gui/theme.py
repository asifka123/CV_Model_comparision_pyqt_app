DARK = """
QWidget { background:#1e2127; color:#d7dae0; font-family:'Segoe UI',Arial; font-size:13px; }
QMainWindow, QStackedWidget > QWidget { background:#1e2127; }
QFrame#card, QGroupBox { background:#262a31; border:1px solid #343a44; border-radius:8px; }
QGroupBox { margin-top:14px; padding:10px; font-weight:600; }
QGroupBox::title { subcontrol-origin:margin; left:12px; padding:0 4px; }
QPushButton { background:#3b4252; border:1px solid #4a5264; border-radius:6px; padding:6px 12px; }
QPushButton:hover { background:#4a5264; } QPushButton:disabled { color:#777; background:#2c3038; }
QPushButton#primary { background:#2f6fed; border-color:#2f6fed; color:white; }
QPushButton#primary:hover { background:#4a82f2; }
QPushButton#danger { background:#b3414a; border-color:#b3414a; color:white; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit { background:#171a1f;
  border:1px solid #3b4252; border-radius:5px; padding:4px; }
QListWidget#nav { background:#16181d; border:none; min-width:170px; max-width:170px; padding-top:8px; }
QListWidget#nav::item { padding:11px 14px; border-radius:6px; margin:2px 8px; }
QListWidget#nav::item:selected { background:#2f6fed; color:white; }
QTableWidget, QListWidget, QTreeWidget { background:#171a1f; border:1px solid #343a44; gridline-color:#2c3038;
  alternate-background-color:#1b1e24; }
QHeaderView::section { background:#2c3038; border:none; padding:5px; }
QTabWidget::pane { border:1px solid #343a44; border-radius:6px; }
QTabBar::tab { background:#262a31; padding:7px 14px; border-top-left-radius:6px; border-top-right-radius:6px; }
QTabBar::tab:selected { background:#2f6fed; color:white; }
QProgressBar { border:1px solid #3b4252; border-radius:5px; text-align:center; background:#171a1f; }
QProgressBar::chunk { background:#2f6fed; border-radius:4px; }
QLabel#title { font-size:20px; font-weight:700; } QLabel#muted { color:#8a92a3; }
QLabel#ok { color:#5fd38d; } QLabel#bad { color:#f06a6a; } QLabel#warn { color:#e8b34a; }
QStatusBar { background:#16181d; }
"""

LIGHT = """
QWidget { background:#f4f5f7; color:#1f2328; font-family:'Segoe UI',Arial; font-size:13px; }
QFrame#card, QGroupBox { background:#ffffff; border:1px solid #d5d9e0; border-radius:8px; }
QGroupBox { margin-top:14px; padding:10px; font-weight:600; }
QGroupBox::title { subcontrol-origin:margin; left:12px; padding:0 4px; }
QPushButton { background:#e6e9ef; border:1px solid #c5cad3; border-radius:6px; padding:6px 12px; }
QPushButton:hover { background:#d9dde5; }
QPushButton#primary { background:#2f6fed; border-color:#2f6fed; color:white; }
QPushButton#danger { background:#c9484f; border-color:#c9484f; color:white; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit { background:#fff; border:1px solid #c5cad3; border-radius:5px; padding:4px; }
QListWidget#nav { background:#e9ecf1; border:none; min-width:170px; max-width:170px; padding-top:8px; }
QListWidget#nav::item { padding:11px 14px; border-radius:6px; margin:2px 8px; }
QListWidget#nav::item:selected { background:#2f6fed; color:white; }
QTableWidget, QListWidget { background:#fff; border:1px solid #d5d9e0; }
QHeaderView::section { background:#e6e9ef; border:none; padding:5px; }
QLabel#title { font-size:20px; font-weight:700; } QLabel#muted { color:#6b7280; }
QLabel#ok { color:#18864b; } QLabel#bad { color:#c0392b; } QLabel#warn { color:#a86b00; }
"""


def stylesheet(name: str) -> str:
    return LIGHT if name == "light" else DARK
