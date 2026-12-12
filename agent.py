import os
import random
from collections import deque
from typing import Deque, List, Optional, Tuple

import pygame
import torch

from game import SnakeGameAI
from model import Linear_QNet, QTrainer
from visualizer import NetworkVisualizer, ProgressPanel


class Agent:
    def __init__(
        self,
        model_path: str = "model.pth",
        batch_size: int = 1000,
        max_memory: int = 100_000,
        gamma: float = 0.9,
        lr: float = 0.001,
    ) -> None:
        self.n_games = 0
        self.epsilon = 0
        self.gamma = gamma
        self.lr = lr
        self.batch_size = batch_size
        self.memory: Deque[Tuple[List[int], List[int], float, List[int], bool]] = deque(
            maxlen=max_memory
        )
        self.model = Linear_QNet()
        self.trainer = QTrainer(self.model, learning_rate=lr, gamma=gamma)
        self.model_path = model_path
        self.last_was_random = False

    def remember(
        self,
        state: List[int],
        action: List[int],
        reward: float,
        next_state: List[int],
        done: bool,
    ) -> None:
        self.memory.append((state, action, reward, next_state, done))

    def train_short_memory(
        self,
        state: List[int],
        action: List[int],
        reward: float,
        next_state: List[int],
        done: bool,
    ) -> None:
        self.trainer.train_step(state, action, reward, next_state, done)

    def train_long_memory(self) -> None:
        if len(self.memory) > self.batch_size:
            mini_sample = random.sample(self.memory, self.batch_size)
        else:
            mini_sample = list(self.memory)

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def get_action(self, state: List[int]) -> List[int]:
        # epsilon is high at the start and decreases as more games are completed.
        self.epsilon = 80 - self.n_games
        final_move = [0, 0, 0]
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
            self.last_was_random = True
        else:
            state_tensor = torch.tensor(state, dtype=torch.float).unsqueeze(0)
            prediction = self.model(state_tensor)
            move = torch.argmax(prediction).item()
            final_move[move] = 1
            self.last_was_random = False
        return final_move

    def get_action_with_type(self, state: List[int]) -> Tuple[List[int], bool]:
        """Return action and whether the move was selected randomly."""
        action = self.get_action(state)
        return action, self.last_was_random

    def load(self, file_name: Optional[str] = None) -> None:
        path = file_name or self.model_path
        if os.path.isfile(path):
            self.model.load_state_dict(torch.load(path, map_location="cpu"))
            self.model.eval()


def train(render: bool = True, fps: int = 500, network_update_interval: int = 5) -> None:
    """Train while displaying the combined Pygame dashboard."""
    agent = Agent()
    pygame.init()
    pygame.display.set_caption("Snake AI Dashboard")
    screen = pygame.display.set_mode((1280, 720))
    clock = pygame.time.Clock()
    game = SnakeGameAI(render=False, fps=fps)

    font = pygame.font.Font(None, 24)
    network_panel = NetworkVisualizer(pygame.Rect(640, 0, 640, 480), font)
    progress_panel = ProgressPanel(pygame.Rect(0, 480, 1280, 240), font)

    game_surface = pygame.Surface((640, 480))
    plot_scores_list: List[int] = []
    mean_scores: List[float] = []
    loss_scores: List[float] = []
    record = 0
    total_steps = 0
    current_reward = 0.0
    paused = False
    visualization_on = render
    previous_fps = fps
    if not visualization_on:
        fps = 500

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
                    if visualization_on:
                        fps = previous_fps
                    else:
                        previous_fps = fps
                        fps = 500
                if event.key == pygame.K_s:
                    agent.model.save(agent.model_path)
                    print(f"Model saved to {agent.model_path}")

        if paused:
            if visualization_on:
                screen.fill((0, 0, 0))
                game.draw(game_surface)
                screen.blit(game_surface, (0, 0))
                network_panel.draw(screen, agent.model)
                mean50 = (
                    sum(plot_scores_list[-50:]) / len(plot_scores_list[-50:])
                    if plot_scores_list else 0.0
                )
                progress_panel.draw(
                    screen, agent.n_games, game.score, record, mean50,
                    agent.epsilon, current_reward, total_steps, fps, True,
                    visualization_on, plot_scores_list, mean_scores, loss_scores,
                )
                pygame.display.flip()
            clock.tick(30)
            continue

        state_old = game.get_state()
        final_move = agent.get_action(state_old)
        reward, done, score = game.play_step(final_move)
        state_new = game.get_state()
        total_steps += 1
        current_reward = reward

        agent.train_short_memory(state_old, final_move, reward, state_new, done)
        agent.remember(state_old, final_move, reward, state_new, done)

        if visualization_on and total_steps % network_update_interval == 0:
            chosen_action = final_move.index(1)
            network_panel.update(
                agent.model,
                state_old,
                chosen_action,
                agent.last_was_random,
            )

        if done:
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if score > record:
                record = score
                agent.model.save(agent.model_path)

            print(
                f"Game {agent.n_games}, "
                f"Score {score}, "
                f"Record {record}"
            )
            plot_scores_list.append(score)
            mean_scores.append(
                sum(plot_scores_list[-50:]) / len(plot_scores_list[-50:])
            )
            loss_scores.append(agent.trainer.last_loss)

        if visualization_on:
            screen.fill((0, 0, 0))
            game.draw(game_surface)
            screen.blit(game_surface, (0, 0))
            network_panel.draw(screen, agent.model)
            mean50 = (
                sum(plot_scores_list[-50:]) / len(plot_scores_list[-50:])
                if plot_scores_list else 0.0
            )
            progress_panel.draw(
                screen,
                agent.n_games,
                game.score,
                record,
                mean50,
                agent.epsilon,
                current_reward,
                total_steps,
                fps,
                paused,
                visualization_on,
                plot_scores_list,
                mean_scores,
                loss_scores,
            )
            pygame.display.flip()
            clock.tick(fps)


if __name__ == "__main__":
    train()
