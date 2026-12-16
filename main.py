from digital_twin.api import app
from digital_twin.frontend import register_pages
from nicegui import ui
register_pages()
ui.run_with(app)
