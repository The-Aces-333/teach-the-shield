"""Pygame window for drawing the board (used by play.py and train.py --watch)."""
from __future__ import annotations

import pygame

COLORS = {0: (25, 25, 30), 1: (60, 180, 90), 2: (140, 240, 150), 3: (230, 70, 70)}
BG = (10, 10, 12)
TEXT = (230, 230, 230)
BOARD_PX = 520   # maximum board size in pixels
HUD_PX = 54
# body gradient: light green next to the head -> dark blue at the tail
BODY_NEAR = (110, 225, 120)
BODY_FAR = (25, 70, 140)
HEAD = (235, 255, 160)


def body_color(i: int, length: int) -> tuple[int, int, int]:
    """Colour of segment i (0 = head) in a snake of `length` cells."""
    if i == 0:
        return HEAD
    t = (i - 1) / max(1, length - 2)
    return tuple(round(a + (b - a) * t) for a, b in zip(BODY_NEAR, BODY_FAR))


class Renderer:
    def __init__(self, title: str = "snake-rl"):
        pygame.init()
        pygame.display.set_caption(title)
        self.font = pygame.font.SysFont("consolas", 18)
        self.clock = pygame.time.Clock()
        self.n = None
        self.screen = None
        self.closed = False
        self.keys: list[int] = []

    def _setup(self, n: int):
        self.n = n
        self.cell = max(8, min(48, BOARD_PX // n))
        side = self.cell * n
        self.screen = pygame.display.set_mode((max(side, 420), side + HUD_PX))

    def pump(self) -> list[int]:
        """Processes events so the window does not freeze. Returns pressed keys."""
        self.keys = []
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.closed = True
            elif ev.type == pygame.KEYDOWN:
                self.keys.append(ev.key)
        return self.keys

    def draw(self, grid, lines: list[str], fps: int | None = None, body=None):
        """Draws the board. If `body` is given (list of cells, head first),
        the body is painted with a gradient to tell head from tail."""
        n = grid.shape[0]
        if n != self.n:
            self._setup(n)
        self.screen.fill(BG)
        c = self.cell
        for i in range(n):
            for j in range(n):
                v = int(grid[i, j])
                if body is not None and v in (1, 2):
                    v = 0  # the body is painted later with a gradient
                pygame.draw.rect(self.screen, COLORS[v], (j * c + 1, i * c + 1, c - 2, c - 2))
        if body is not None:
            L = len(body)
            for k, (i, j) in enumerate(body):
                pygame.draw.rect(self.screen, body_color(k, L), (j * c + 1, i * c + 1, c - 2, c - 2))
        y = n * c + 4
        for line in lines[:2]:
            self.screen.blit(self.font.render(line, True, TEXT), (6, y))
            y += 24
        pygame.display.flip()
        if fps:
            self.clock.tick(fps)

    def close(self):
        pygame.quit()
