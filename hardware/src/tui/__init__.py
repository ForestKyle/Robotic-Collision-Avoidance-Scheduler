"""
TUI (Text User Interface) package for headless robot control.

Provides terminal-based interface with:
- Sixel/block character camera rendering
- Real-time metrics display
- Keyboard control support
"""

from tui.camera_renderer import SixelRenderer, BlockCharRenderer, RichBlockRenderer, get_best_renderer
