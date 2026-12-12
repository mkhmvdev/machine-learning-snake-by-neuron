import os
from typing import List

import pygame
import torch

from game import SnakeGameAI
from model import Linear_QNet
from visualizer import NetworkVisualizer, ProgressPanel


def play(model_path: str = "model.pth", fps: int = 20) -> None:
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}. Train it first with: python3 agent.py"
        )

    pygame.init()
    pygame.display.set_caption("Snake AI - Playback")
    screen = pygame.display.set_mode((1280, 720))
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 24)
    network_panel = NetworkVisualizer(pygame.Rect(640, 0, 640, 480), font)
    progress_panel = ProgressPanel(pygame.Rect(0, 480, 1280, 240), font)
    game_surface = pygame.Surface((640, 480))

    model = Linear_QNet()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    game = SnakeGameAI(render=False, fps=fps)

    paused = False
    visualization_on = True
    current_reward = 0.0
    total_steps = 0
    scores: List[float] = []
    mean_scores: List[float] = []
    losses: List[float] = []
    record = 0

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    return
                if event.key == pygame.K_SPACE:
                    paused = not paused
                if event.key == pygame.K_UP:
                    fps = min(5000, fps + 25)
                if event.key == pygame.K_DOWN:
                    fps = max(5, fps - 25)
                if event.key == pygame.K_v:
                    visualization_on = not visualization_on
                if event.key == pygame.K_s:
                    model.save(model_path)

        if paused:
            if visualization_on:
                screen.fill((0, 0, 0))
                game.draw(game_surface)
                screen.blit(game_surface, (0, 0))
                network_panel.draw(screen, model)
                progress_panel.draw(
                    screen, len(scores), game.score, record,
                    mean_scores[-1] if mean_scores else 0.0,
                    0.0, current_reward, total_steps, fps, True,
                    visualization_on, scores, mean_scores, losses,
                )
                pygame.display.flip()
            clock.tick(30)
            continue

        state = game.get_state()
        state_tensor = torch.tensor(state, dtype=torch.float).unsqueeze(0)
        with torch.no_grad():
            _, q_values = model.forward_with_activations(state_tensor)
        chosen_action = int(torch.argmax(q_values).item())
        action = [0, 0, 0]
        action[chosen_action] = 1

        reward, done, score = game.play_step(action)
        current_reward = reward
        total_steps += 1

        if total_steps % 5 == 0:
            network_panel.update(model, state, chosen_action, False)

        if done:
            record = max(record, score)
            scores.append(score)
            mean_scores.append(
                sum(scores[-50:]) / len(scores[-50:])
            )
            game.reset()
            print(f"Playback game {len(scores)}, Score {score}, Record {record}")

        if visualization_on:
            screen.fill((0, 0, 0))
            game.draw(game_surface)
            screen.blit(game_surface, (0, 0))
            network_panel.draw(screen, model)
            progress_panel.draw(
                screen, len(scores), game.score, record,
                mean_scores[-1] if mean_scores else 0.0,
                0.0, current_reward, total_steps, fps, False,
                visualization_on, scores, mean_scores, losses,
            )
            pygame.display.flip()
            clock.tick(fps)


if __name__ == "__main__":
    play()
