from collections import deque
from typing import Deque, List, Optional, Sequence, Tuple

import pygame
import torch

from model import Linear_QNet


class NetworkVisualizer:
    """Draw the real 11 -> 256 -> 3 network in Pygame."""

    def __init__(self, rect: pygame.Rect, font: pygame.font.Font) -> None:
        self.rect = rect
        self.font = font
        self.small_font = pygame.font.Font(None, 16)
        self.input_labels = [
            "Danger straight", "Danger right", "Danger left",
            "Dir left", "Dir right", "Dir up", "Dir down",
            "Food left", "Food right", "Food up", "Food down",
        ]
        self.output_labels = ["Straight", "Right", "Left"]
        self.input_positions = self._column_positions(rect.left + 100, 11)
        self.hidden_positions = self._column_positions(rect.left + 340, 16)
        self.output_positions = self._column_positions(rect.right - 75, 3)
        self.hidden_indices: List[int] = list(range(16))
        self.input_values: List[float] = [0.0] * 11
        self.hidden_values: List[float] = [0.0] * 16
        self.output_values: List[float] = [0.0] * 3
        self.chosen_action = 0
        self.random_move = False

    def _column_positions(self, x: int, count: int) -> List[Tuple[int, int]]:
        top = self.rect.top + 52
        bottom = self.rect.bottom - 38
        if count == 1:
            return [(x, (top + bottom) // 2)]
        spacing = (bottom - top) / (count - 1)
        return [(x, int(top + i * spacing)) for i in range(count)]

    @staticmethod
    def _brightness(value: float) -> float:
        return min(1.0, abs(float(value)))

    def update(
        self,
        model: Linear_QNet,
        state: Sequence[float],
        chosen_action: int,
        random_move: bool,
    ) -> None:
        model.eval()
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            hidden, q_values = model.forward_with_activations(state_tensor)

        hidden_cpu = hidden.squeeze(0)
        q_cpu = q_values.squeeze(0)
        strengths = torch.abs(hidden_cpu)
        self.hidden_indices = torch.topk(
            strengths,
            k=min(16, hidden_cpu.numel()),
        ).indices.tolist()
        self.hidden_values = hidden_cpu[self.hidden_indices].tolist()
        self.input_values = [float(value) for value in state]
        self.output_values = q_cpu.tolist()
        self.chosen_action = chosen_action
        self.random_move = random_move

    def draw(self, surface: pygame.Surface, model: Linear_QNet) -> None:
        pygame.draw.rect(surface, (10, 18, 30), self.rect)
        pygame.draw.rect(surface, (70, 82, 105), self.rect, 2)
        title = self.font.render("NEURAL NETWORK", True, (230, 235, 245))
        surface.blit(title, (self.rect.left + 12, self.rect.top + 12))

        # Cache/static connection positions and only draw strongest links.
        input_weights = model.linear1.weight.detach()
        hidden_output_weights = model.linear2.weight.detach()
        strongest_input = []
        for hidden_index in self.hidden_indices:
            row = input_weights[hidden_index]
            strongest = torch.topk(row.abs(), k=3).indices.tolist()
            for input_index in strongest:
                strongest_input.append((input_index, hidden_index))

        strongest_output = []
        for output_index in range(3):
            row = hidden_output_weights[output_index]
            strongest = torch.topk(row.abs(), k=16).indices.tolist()
            for hidden_index in strongest:
                strongest_output.append((hidden_index, output_index))

        # Input -> hidden connections.
        for input_index, hidden_index in strongest_input:
            hidden_pos_index = self.hidden_indices.index(hidden_index)
            weight = float(input_weights[hidden_index, input_index])
            self._draw_connection(
                surface,
                self.input_positions[input_index],
                self.hidden_positions[hidden_pos_index],
                weight,
            )

        # Hidden -> output connections.
        for hidden_index, output_index in strongest_output:
            if hidden_index not in self.hidden_indices:
                continue
            hidden_pos_index = self.hidden_indices.index(hidden_index)
            weight = float(hidden_output_weights[output_index, hidden_index])
            self._draw_connection(
                surface,
                self.hidden_positions[hidden_pos_index],
                self.output_positions[output_index],
                weight,
            )

        for index, (x, y) in enumerate(self.input_positions):
            value = self.input_values[index]
            color = self._neuron_color(value, binary=True)
            pygame.draw.circle(surface, color, (x, y), 8)
            label = self.small_font.render(self.input_labels[index], True, (210, 215, 225))
            surface.blit(label, (x - 92, y - 7))

        for position_index, (hidden_index, (x, y)) in enumerate(
            zip(self.hidden_indices, self.hidden_positions)
        ):
            value = self.hidden_values[position_index]
            pygame.draw.circle(surface, self._neuron_color(value), (x, y), 8)

        more = self.small_font.render("+240 more", True, (170, 175, 185))
        surface.blit(more, (self.rect.left + 314, self.rect.bottom - 20))

        for index, (x, y) in enumerate(self.output_positions):
            value = self.output_values[index]
            color = self._neuron_color(value)
            pygame.draw.circle(surface, color, (x, y), 12)
            if index == self.chosen_action:
                pygame.draw.circle(surface, (255, 215, 0), (x, y), 16, 3)
            label = self.small_font.render(self.output_labels[index], True, (220, 225, 235))
            surface.blit(label, (x - 25, y + 18))

        move_text = "RANDOM" if self.random_move else "NETWORK"
        move_color = (255, 120, 120) if self.random_move else (100, 220, 255)
        surface.blit(
            self.small_font.render(move_text, True, move_color),
            (self.rect.right - 92, self.rect.top + 14),
        )

    def _draw_connection(
        self,
        surface: pygame.Surface,
        start: Tuple[int, int],
        end: Tuple[int, int],
        weight: float,
    ) -> None:
        magnitude = min(1.0, abs(weight))
        color = (
            (40 + int(215 * magnitude), 210, 120)
            if weight >= 0
            else (210, 40 + int(215 * (1 - magnitude)), 120)
        )
        pygame.draw.line(surface, color, start, end, 1 if magnitude < 0.35 else 2)

    @staticmethod
    def _neuron_color(value: float, binary: bool = False) -> Tuple[int, int, int]:
        amount = 1.0 if binary and value > 0 else min(1.0, abs(float(value)))
        if value > 0:
            return (30, int(80 + 175 * amount), int(100 + 155 * amount))
        if value < 0:
            return (int(80 + 175 * amount), 80, int(80 * (1 - amount)))
        return (55, 65, 82)


class ProgressPanel:
    """Pygame text and charts for training statistics."""

    def __init__(self, rect: pygame.Rect, font: pygame.font.Font) -> None:
        self.rect = rect
        self.font = font
        self.small_font = pygame.font.Font(None, 18)

    def draw(
        self,
        surface: pygame.Surface,
        game_number: int,
        score: int,
        record: int,
        mean_score: float,
        epsilon: float,
        reward: float,
        total_steps: int,
        fps: int,
        paused: bool,
        visualization_on: bool,
        scores: Sequence[float],
        mean_scores: Sequence[float],
        losses: Sequence[float],
    ) -> None:
        pygame.draw.rect(surface, (12, 18, 28), self.rect)
        pygame.draw.rect(surface, (70, 82, 105), self.rect, 2)

        stats = [
            f"Game: {game_number}",
            f"Score: {score}",
            f"Record: {record}",
            f"Mean/50: {mean_score:.2f}",
            f"Epsilon: {epsilon:.1f}",
            f"Reward: {reward:+.1f}",
            f"Steps: {total_steps}",
            f"FPS: {fps}",
        ]
        for index, text in enumerate(stats):
            x = 20 + (index % 4) * 150
            y = 496 + (index // 4) * 24
            surface.blit(self.small_font.render(text, True, (220, 225, 235)), (x, y))

        state = "PAUSED" if paused else ("VISUAL ON" if visualization_on else "VISUAL OFF")
        surface.blit(
            self.small_font.render(state, True, (255, 215, 90)),
            (520, 496),
        )

        chart_x = 620
        chart_w = 640
        chart_y = 498
        chart_h = 145
        pygame.draw.rect(surface, (18, 26, 40), (chart_x, chart_y, chart_w, chart_h))
        pygame.draw.rect(surface, (70, 82, 105), (chart_x, chart_y, chart_w, chart_h), 1)
        chart_rect = pygame.Rect(chart_x, chart_y, chart_w, chart_h)
        combined = list(scores) + list(mean_scores)
        self._draw_line_chart(surface, chart_rect, scores, (100, 220, 255),
                              scale_values=combined)
        self._draw_line_chart(surface, chart_rect, mean_scores, (255, 215, 90),
                              scale_values=combined)

        epsilon_ratio = min(1.0, epsilon / 80.0)
        bar_rect = pygame.Rect(20, 552, 580, 18)
        pygame.draw.rect(surface, (40, 45, 55), bar_rect)
        pygame.draw.rect(
            surface,
            (255, 150, 70),
            (bar_rect.left, bar_rect.top, int(bar_rect.width * epsilon_ratio), bar_rect.height),
        )
        pygame.draw.rect(surface, (120, 130, 145), bar_rect, 1)
        surface.blit(
            self.small_font.render("Exploration -> Exploitation", True, (210, 215, 225)),
            (20, 575),
        )

        loss_rect = pygame.Rect(20, 600, 580, 48)
        pygame.draw.rect(surface, (18, 26, 40), loss_rect)
        pygame.draw.rect(surface, (70, 82, 105), loss_rect, 1)
        self._draw_line_chart(surface, loss_rect, losses, (255, 120, 120))
        surface.blit(self.small_font.render("Loss", True, (210, 215, 225)), (24, 604))

    def _draw_line_chart(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        values: Sequence[float],
        color: Tuple[int, int, int],
        scale_values: Optional[Sequence[float]] = None,
    ) -> None:
        if len(values) < 2:
            return
        values = list(values)
        scale_values = list(scale_values) if scale_values else values
        minimum = min(scale_values)
        maximum = max(scale_values)
        if maximum == minimum:
            maximum = minimum + 1.0
        points = []
        for index, value in enumerate(values[-200:]):
            recent = values[-200:]
            ratio_x = index / max(1, len(recent) - 1)
            ratio_y = (value - minimum) / (maximum - minimum)
            x = int(rect.left + 8 + ratio_x * (rect.width - 16))
            y = int(rect.bottom - 8 - ratio_y * (rect.height - 16))
            points.append((x, y))
        if len(points) > 1:
            pygame.draw.lines(surface, color, False, points, 2)
