"""embsys model compare - entry point."""
import sys


def main() -> int:
    from PyQt6.QtWidgets import QApplication
    from core.model_manager import AppContext
    from gui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("embsys model compare")
    ctx = AppContext()
    win = MainWindow(ctx)
    win.apply_theme(ctx.settings.theme)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
