"""
Camera frame rendering for TUI display.

Provides multiple rendering modes:
- Sixel: High-quality inline graphics (requires terminal support)
- Block: Unicode block characters with ANSI colors (universal)
"""

import sys
from abc import ABC, abstractmethod
from typing import Optional, List, Tuple

import numpy as np

# Try to import sixel library
try:
    import sixel
    SIXEL_AVAILABLE = True
except ImportError:
    SIXEL_AVAILABLE = False

# Try to import PIL for image processing
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


class CameraRenderer(ABC):
    """Abstract base class for camera frame rendering."""

    @abstractmethod
    def render(self, frame: np.ndarray, detections: List = None) -> str:
        """
        Render a camera frame to terminal output.

        Args:
            frame: BGR or RGB numpy array (H, W, 3)
            detections: Optional list of detections to overlay

        Returns:
            String to print to terminal
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this renderer is available on current system."""
        pass

    def draw_detection_box(
        self,
        frame: np.ndarray,
        x: int, y: int, w: int, h: int,
        label: str = "",
        color: Tuple[int, int, int] = (0, 255, 0)
    ) -> np.ndarray:
        """
        Draw a detection bounding box on frame.

        Args:
            frame: Input frame (modified in place)
            x, y: Top-left corner
            w, h: Width and height
            label: Optional label text
            color: RGB color tuple

        Returns:
            Modified frame
        """
        import cv2
        # Draw rectangle
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        # Draw label background and text
        if label:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1
            (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
            cv2.rectangle(frame, (x, y - text_h - 4), (x + text_w, y), color, -1)
            cv2.putText(frame, label, (x, y - 2), font, font_scale, (0, 0, 0), thickness)
        return frame


class SixelRenderer(CameraRenderer):
    """
    Sixel graphics renderer for terminals that support it.

    Sixel provides inline bitmap graphics in the terminal with good quality.
    Supported by: iTerm2, mlterm, xterm (with sixel), foot, Windows Terminal.
    """

    def __init__(self, width: int = 320, height: int = 240):
        """
        Initialize Sixel renderer.

        Args:
            width: Output width in pixels
            height: Output height in pixels
        """
        self.width = width
        self.height = height
        self._writer = None

        if SIXEL_AVAILABLE:
            try:
                self._writer = sixel.SixelWriter()
            except Exception:
                self._writer = None

    def is_available(self) -> bool:
        """Check if Sixel rendering is available."""
        return SIXEL_AVAILABLE and self._writer is not None and PIL_AVAILABLE

    def render(self, frame: np.ndarray, detections: List = None) -> str:
        """
        Render frame as Sixel graphics.

        Args:
            frame: BGR numpy array
            detections: Optional detection list for overlay

        Returns:
            Sixel escape sequence string
        """
        if not self.is_available():
            return "[Sixel not available]"

        try:
            import cv2
            from io import BytesIO

            # Draw detections if provided
            if detections:
                frame = frame.copy()
                for det in detections:
                    if hasattr(det, 'bbox'):
                        x, y, w, h = det.bbox
                        label = getattr(det, 'label', '')
                        self.draw_detection_box(frame, x, y, w, h, label)

            # Resize frame
            frame_resized = cv2.resize(frame, (self.width, self.height))

            # Convert BGR to RGB
            if frame_resized.shape[2] == 3:
                frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            else:
                frame_rgb = frame_resized

            # Convert to PIL Image
            img = Image.fromarray(frame_rgb)

            # Write to buffer as sixel
            buffer = BytesIO()
            self._writer.draw(img, buffer)
            buffer.seek(0)

            return buffer.read().decode('utf-8')

        except Exception as e:
            return f"[Sixel error: {e}]"


class BlockCharRenderer(CameraRenderer):
    """
    Unicode block character renderer for universal terminal support.

    Uses half-block characters (▀▄) with ANSI 24-bit color to create
    a low-resolution but universally compatible image display.
    """

    # Unicode half-block characters
    UPPER_HALF = '▀'
    LOWER_HALF = '▄'
    FULL_BLOCK = '█'

    def __init__(self, char_width: int = 80, char_height: int = 24):
        """
        Initialize block character renderer.

        Args:
            char_width: Output width in characters
            char_height: Output height in characters (each char = 2 pixels vertically)
        """
        self.char_width = char_width
        self.char_height = char_height
        # Effective pixel resolution
        self.pixel_width = char_width
        self.pixel_height = char_height * 2  # Half-blocks double vertical res

    def is_available(self) -> bool:
        """Block rendering is always available."""
        return True

    def _rgb_to_ansi(self, r: int, g: int, b: int, foreground: bool = True) -> str:
        """Convert RGB to ANSI 24-bit color escape sequence."""
        code = 38 if foreground else 48  # 38 = foreground, 48 = background
        return f"\033[{code};2;{r};{g};{b}m"

    def _reset_color(self) -> str:
        """Reset ANSI color."""
        return "\033[0m"

    def render(self, frame: np.ndarray, detections: List = None) -> str:
        """
        Render frame as colored block characters.

        Args:
            frame: BGR numpy array
            detections: Optional detection list for overlay

        Returns:
            ANSI-colored string of block characters
        """
        try:
            # Try to resize with cv2, fall back to numpy
            try:
                import cv2
                frame_resized = cv2.resize(frame, (self.pixel_width, self.pixel_height))
                # OpenCV uses BGR, convert to RGB
                if len(frame_resized.shape) == 3 and frame_resized.shape[2] == 3:
                    frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                else:
                    frame_rgb = frame_resized
            except ImportError:
                # Fallback: simple nearest-neighbor resize with numpy
                h, w = frame.shape[:2]
                y_indices = np.linspace(0, h - 1, self.pixel_height).astype(int)
                x_indices = np.linspace(0, w - 1, self.pixel_width).astype(int)
                frame_rgb = frame[np.ix_(y_indices, x_indices)]

            # Build output string
            lines = []

            for y in range(0, self.pixel_height, 2):
                line = ""
                for x in range(self.pixel_width):
                    # Get top pixel color (RGB order)
                    pixel = frame_rgb[y, x]
                    if len(pixel) >= 3:
                        top_r, top_g, top_b = int(pixel[0]), int(pixel[1]), int(pixel[2])
                    else:
                        top_r = top_g = top_b = int(pixel[0])

                    # Get bottom pixel color (if exists)
                    if y + 1 < self.pixel_height:
                        pixel = frame_rgb[y + 1, x]
                        if len(pixel) >= 3:
                            bot_r, bot_g, bot_b = int(pixel[0]), int(pixel[1]), int(pixel[2])
                        else:
                            bot_r = bot_g = bot_b = int(pixel[0])
                    else:
                        bot_r, bot_g, bot_b = top_r, top_g, top_b

                    # Use upper half block with:
                    # - foreground = top pixel color
                    # - background = bottom pixel color
                    line += self._rgb_to_ansi(top_r, top_g, top_b, foreground=True)
                    line += self._rgb_to_ansi(bot_r, bot_g, bot_b, foreground=False)
                    line += self.UPPER_HALF

                line += self._reset_color()
                lines.append(line)

            return '\n'.join(lines)

        except Exception as e:
            return f"[Block render error: {e}]"


class NoOpRenderer(CameraRenderer):
    """No-op renderer for when camera display is disabled."""

    def is_available(self) -> bool:
        return True

    def render(self, frame: np.ndarray, detections: List = None) -> str:
        return "[Camera display disabled]"


class RichBlockRenderer:
    """
    Camera renderer using Rich's native Text styling.

    This avoids ANSI escape code issues with Rich's Live display
    by returning Rich Text objects directly.
    """

    UPPER_HALF = '▀'

    def __init__(self, char_width: int = None, char_height: int = None, console_width: int = None):
        """
        Initialize Rich block renderer.

        Args:
            char_width: Output width in characters (auto-calculated if None)
            char_height: Output height in characters (auto-calculated if None)
            console_width: Console width for auto-calculation
        """
        # Auto-calculate dimensions based on console width
        if console_width is not None and char_width is None:
            # Reserve ~35% for sidebar, subtract panel borders
            available = int(console_width * 0.60) - 4
            self.char_width = max(40, min(available, 100))
        else:
            self.char_width = char_width if char_width else 60

        # Cap height to fit in typical terminal (leave room for other panels)
        # Max ~15 char rows = 30 pixel rows, which fits most layouts
        if char_height is None:
            self.char_height = min(15, max(8, int(self.char_width * 0.25)))
        else:
            self.char_height = char_height

    def is_available(self) -> bool:
        return True

    def render(self, frame: np.ndarray, detections: List = None) -> str:
        """Fallback string render."""
        return "[Use render_rich() instead]"

    def render_rich(self, frame: np.ndarray):
        """
        Render frame as Rich Text with native styling.

        Args:
            frame: BGR numpy array from camera

        Returns:
            rich.text.Text object with styled block characters
        """
        from rich.text import Text

        try:
            import cv2

            # Resize frame to character grid dimensions
            # Each character represents 2 vertical pixels
            target_h = self.char_height * 2
            target_w = self.char_width
            small = cv2.resize(frame, (target_w, target_h))

            # Build Rich Text object
            text = Text()

            for y in range(0, target_h, 2):
                for x in range(target_w):
                    # Get top pixel (BGR format from OpenCV)
                    top_b, top_g, top_r = int(small[y, x, 0]), int(small[y, x, 1]), int(small[y, x, 2])

                    # Get bottom pixel
                    if y + 1 < target_h:
                        bot_b, bot_g, bot_r = int(small[y+1, x, 0]), int(small[y+1, x, 1]), int(small[y+1, x, 2])
                    else:
                        bot_b, bot_g, bot_r = top_b, top_g, top_r

                    # Rich style: foreground for top pixel, background for bottom
                    style = f"rgb({top_r},{top_g},{top_b}) on rgb({bot_r},{bot_g},{bot_b})"
                    text.append(self.UPPER_HALF, style=style)

                if y + 2 < target_h:
                    text.append("\n")

            return text

        except Exception as e:
            from rich.text import Text
            return Text(f"[Render error: {e}]", style="red")


def get_best_renderer(
    preferred: str = "block",
    char_width: int = None,
    char_height: int = None,
    console_width: int = None
):
    """
    Get the best available renderer.

    Args:
        preferred: Preferred renderer ("sixel", "block", "rich", "off")
        char_width: Width for block renderer (auto if None)
        char_height: Height for block renderer (auto if None)
        console_width: Console width for auto-sizing

    Returns:
        Renderer instance (RichBlockRenderer for "block"/"rich", others as before)
    """
    if preferred == "off":
        return NoOpRenderer()

    if preferred == "sixel":
        w = char_width if char_width else 60
        h = char_height if char_height else 24
        renderer = SixelRenderer(width=w * 4, height=h * 8)
        if renderer.is_available():
            return renderer
        # Fall back to rich block renderer
        print("Sixel not available, falling back to Rich block renderer", file=sys.stderr)

    # Default: use RichBlockRenderer (works best with Rich Live display)
    return RichBlockRenderer(char_width=char_width, char_height=char_height, console_width=console_width)


def detect_sixel_support() -> bool:
    """
    Attempt to detect if terminal supports Sixel graphics.

    This is a heuristic based on terminal type and environment.

    Returns:
        True if Sixel is likely supported
    """
    import os

    # Check TERM environment variable
    term = os.environ.get('TERM', '')
    term_program = os.environ.get('TERM_PROGRAM', '')

    # Known Sixel-supporting terminals
    sixel_terms = ['xterm-256color', 'mlterm', 'yaft']
    sixel_programs = ['iTerm.app', 'WezTerm', 'foot', 'mintty']

    if any(t in term for t in sixel_terms):
        return True
    if any(p in term_program for p in sixel_programs):
        return True

    # Check for explicit sixel capability
    if 'sixel' in term.lower():
        return True

    return False
