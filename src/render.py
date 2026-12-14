"""Draws game frames as images (used for the GIF). Only needs Pillow."""
from PIL import Image, ImageDraw, ImageFont

from game import BIRD_R, BIRD_X, HEIGHT, PIPE_GAP, PIPE_W, WIDTH

SKY, PIPE, PIPE_EDGE, BIRD, GROUND = (112, 197, 206), (115, 191, 46), (84, 140, 34), (247, 204, 41), (222, 216, 149)


def _font(size):
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


FONT_BIG, FONT_SMALL = _font(34), _font(20)


def draw_frame(y, alive, pipe_xs, pipe_gaps, score, label):
    img = Image.new("RGB", (WIDTH, HEIGHT), SKY)
    d = ImageDraw.Draw(img)
    for x, g in zip(pipe_xs, pipe_gaps):
        top, bot = g - PIPE_GAP / 2, g + PIPE_GAP / 2
        d.rectangle([x, 0, x + PIPE_W, top], fill=PIPE, outline=PIPE_EDGE, width=3)
        d.rectangle([x, bot, x + PIPE_W, HEIGHT], fill=PIPE, outline=PIPE_EDGE, width=3)
    if alive:
        d.ellipse([BIRD_X - BIRD_R, y - BIRD_R, BIRD_X + BIRD_R, y + BIRD_R],
                  fill=BIRD, outline=(60, 40, 0), width=2)
        d.ellipse([BIRD_X + 3, y - 6, BIRD_X + 8, y - 1], fill="white")
    d.text((WIDTH / 2, 40), str(score), font=FONT_BIG, fill="white", anchor="mm",
           stroke_width=3, stroke_fill="black")
    d.rectangle([0, HEIGHT - 34, WIDTH, HEIGHT], fill=(40, 40, 40))
    d.text((WIDTH / 2, HEIGHT - 17), label, font=FONT_SMALL, fill="white", anchor="mm")
    if not alive:
        d.text((WIDTH / 2, HEIGHT / 2), "CRASHED", font=FONT_BIG, fill=(220, 40, 40), anchor="mm",
               stroke_width=3, stroke_fill="white")
    return img
