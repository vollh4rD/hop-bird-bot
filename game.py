"""Hop Bird - a small original flappy-style game.

Space / click / Up = flap.  R = restart after crashing.  Esc = quit.
The window opens at a fixed screen position (WIN_X, WIN_Y) so bot.py knows where to look.
Colors are flat and distinct on purpose, so the bot can find things by color.
"""
import os
import random
import sys

WIN_X, WIN_Y = 100, 100
W, H = 400, 600
os.environ["SDL_VIDEO_WINDOW_POS"] = f"{WIN_X},{WIN_Y}"

import pygame  # noqa: E402

SKY = (135, 206, 250)
BIRD = (255, 210, 0)
PIPE = (40, 170, 60)
GROUND = (200, 160, 90)
TEXT = (20, 20, 20)

GRAVITY = 0.45
FLAP_V = -7.5
PIPE_W = 64
GAP = 160
PIPE_SPEED = 3
PIPE_EVERY = 95  # frames between pipes
GROUND_H = 60
BIRD_SIZE = 26
BIRD_X = 90


def new_pipe():
    top = random.randint(70, H - GROUND_H - GAP - 70)
    return [float(W), top]  # x, height of top pipe


def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Hop Bird")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 48)
    small = pygame.font.SysFont(None, 26)
    best = 0

    def reset():
        return {"y": H / 2, "v": 0.0, "pipes": [], "t": 0, "score": 0, "dead": False}

    s = reset()
    while True:
        flap = False
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                sys.exit()
            if e.type == pygame.KEYDOWN and e.key in (pygame.K_SPACE, pygame.K_UP):
                flap = True
            if e.type == pygame.MOUSEBUTTONDOWN:
                flap = True
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r and s["dead"]:
                s = reset()

        if not s["dead"]:
            if flap:
                s["v"] = FLAP_V
            s["v"] += GRAVITY
            s["y"] += s["v"]
            s["t"] += 1
            if s["t"] % PIPE_EVERY == 1:
                s["pipes"].append(new_pipe())
            for p in s["pipes"]:
                old = p[0]
                p[0] -= PIPE_SPEED
                if old + PIPE_W >= BIRD_X > p[0] + PIPE_W:
                    s["score"] += 1
            s["pipes"] = [p for p in s["pipes"] if p[0] > -PIPE_W]

            bird = pygame.Rect(BIRD_X, int(s["y"]), BIRD_SIZE, BIRD_SIZE)
            if bird.top < 0 or bird.bottom > H - GROUND_H:
                s["dead"] = True
            for x, top in s["pipes"]:
                if bird.colliderect((x, 0, PIPE_W, top)) or bird.colliderect((x, top + GAP, PIPE_W, H)):
                    s["dead"] = True
            best = max(best, s["score"])
        elif flap:
            s = reset()

        screen.fill(SKY)
        for x, top in s["pipes"]:
            pygame.draw.rect(screen, PIPE, (x, 0, PIPE_W, top))
            pygame.draw.rect(screen, PIPE, (x, top + GAP, PIPE_W, H - GROUND_H - top - GAP))
        pygame.draw.rect(screen, GROUND, (0, H - GROUND_H, W, GROUND_H))
        pygame.draw.rect(screen, BIRD, (BIRD_X, int(s["y"]), BIRD_SIZE, BIRD_SIZE), border_radius=8)
        screen.blit(font.render(str(s["score"]), True, TEXT), (W // 2 - 10, 20))
        screen.blit(small.render(f"best {best}", True, TEXT), (10, H - 40))
        if s["dead"]:
            screen.blit(small.render("crashed - flap or R to restart", True, TEXT), (70, H // 2))
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
