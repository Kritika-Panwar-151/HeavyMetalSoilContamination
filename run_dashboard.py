"""
Entrypoint to launch the Stage 16 Heavy Metal Soil Contamination Research Dashboard.

Usage:
    .venv/bin/python run_dashboard.py [--host 127.0.0.1] [--port 8501]
"""

from src.dashboard.server import main


if __name__ == "__main__":
    main()
