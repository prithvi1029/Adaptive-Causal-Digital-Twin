

"""

Application entry point for the Adaptive Causal Digital Twin.


Project: Adaptive Causal Digital Twin

Course: AAI/CPE/EE 551 - Engineering Programming: Python


This module integrates the FastAPI backend with the NiceGUI frontend
to provide a unified application for industrial equipment monitoring,
health forecasting, predictive maintenance and experimental analysis.


Main responsibilities:
    1. Import the FastAPI application.
    2. Register the NiceGUI dashboard and experimental results pages.
    3. Integrate the frontend with the backend application.
    4. Allow the dashboard and REST API to share the same digital
       twin service within a single server process.


Execution:
    python -m uvicorn main:app --host 127.0.0.1 --port 8001


Application interfaces:
    Dashboard: http://127.0.0.1:8001/
    API documentation: http://127.0.0.1:8001/docs
    Experimental results: http://127.0.0.1:8001/results

"""

from nicegui import ui

from digital_twin.api import app
from digital_twin.frontend import register_pages


# ==========================================================
##### Frontend page registration
# ==========================================================

##### Register the dashboard and experimental results pages.


register_pages()


# ==========================================================
##### Backend and frontend integration
# ==========================================================

##### Mount the NiceGUI frontend on the existing FastAPI application.
#### This allows both interfaces to share the digital twin service.


ui.run_with(app)