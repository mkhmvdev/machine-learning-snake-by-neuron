import os
import random
from enum import Enum
from typing import List, Optional, Tuple

import pygame


class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


class SnakeGameAI:
    """Pygame Snake environment designed for reinforcement learning."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        block_size: int = 20,
        render: bool = True,
        fps: int = 40,
        surface: Optional[pygame.Surface] = None,
    ) -> None:
        if not render:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

        pygame.init()
        self.width = width
        self.height = height
        self.block_size = block_size
        self.render_enabled = render
        self.fps = fps
        self.clock = pygame.time.Clock()
        self.display = surface
        if render and surface is None:
            self.display = pygame.display.set_mode((width, height))
            pygame.display.set_caption("Snake AI")
        self.reset()

    def reset(self) -> None:
        self.direction = Direction.RIGHT
        head_x = self.width // 2
        head_y = self.height // 2
        self.snake = [
            (head_x, head_y),
            (head_x - self.block_size, head_y),
            (head_x - 2 * self.block_size, head_y),
        ]
        self.score = 0
        self.food = self._place_food()
        self.frame_iteration = 0

    def _place_food(self) -> Tuple[int, int]:
        while True:
            x = random.randint(0, (self.width - self.block_size) // self.block_size)
            y = random.randint(0, (self.height - self.block_size) // self.block_size)
            position = (x * self.block_size, y * self.block_size)
            if position not in self.snake:
                return position

    def play_step(self, action: List[int]) -> Tuple[float, bool, int]:
        self.frame_iteration += 1
        reward = 0.0
        game_over = False

        if self.render_enabled:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    raise SystemExit

        # Convert the 3 relative actions into a new absolute direction.
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        index = clock_wise.index(self.direction)
        if action == [1, 0, 0]:
            new_direction = clock_wise[index]
        elif action == [0, 1, 0]:
            new_direction = clock_wise[(index + 1) % 4]
        else:
            new_direction = clock_wise[(index - 1) % 4]
        self.direction = new_direction

        head_x, head_y = self.snake[0]
        if self.direction == Direction.RIGHT:
            head_x += self.block_size
        elif self.direction == Direction.LEFT:
            head_x -= self.block_size
        elif self.direction == Direction.UP:
            head_y -= self.block_size
        elif self.direction == Direction.DOWN:
            head_y += self.block_size
        new_head = (head_x, head_y)

        self.snake.insert(0, new_head)

        if self.is_collision(new_head):
            reward = -10.0
            game_over = True
            self.snake.pop()
            if self.render_enabled:
                self._render()
                self.clock.tick(self.fps)
            return reward, game_over, self.score

        if new_head == self.food:
            self.score += 1
            reward = 10.0
            self.food = self._place_food()
            self.frame_iteration = 0
        else:
            self.snake.pop()

        if self.frame_iteration > 100 * len(self.snake):
            reward = -10.0
            game_over = True

        if self.render_enabled:
            self._render()
            self.clock.tick(self.fps)
        return reward, game_over, self.score

    def is_collision(self, point: Optional[Tuple[int, int]] = None) -> bool:
        point = point if point is not None else self.snake[0]
        x, y = point
        body = self.snake[1:]
        # The tail segment moves away during a normal step, so entering it is safe.
        if len(body) > 0 and point == body[-1]:
            body = body[:-1]
        return (
            x < 0
            or x >= self.width
            or y < 0
            or y >= self.height
            or point in body
        )

    def get_state(self) -> List[int]:
        head_x, head_y = self.snake[0]
        point_l = (head_x - self.block_size, head_y)
        point_r = (head_x + self.block_size, head_y)
        point_u = (head_x, head_y - self.block_size)
        point_d = (head_x, head_y + self.block_size)

        dir_l = self.direction == Direction.LEFT
        dir_r = self.direction == Direction.RIGHT
        dir_u = self.direction == Direction.UP
        dir_d = self.direction == Direction.DOWN

        state = [
            int((dir_r and self.is_collision(point_r)) or
                (dir_l and self.is_collision(point_l)) or
                (dir_u and self.is_collision(point_u)) or
                (dir_d and self.is_collision(point_d))),
            int((dir_u and self.is_collision(point_r)) or
                (dir_d and self.is_collision(point_l)) or
                (dir_l and self.is_collision(point_u)) or
                (dir_r and self.is_collision(point_d))),
            int((dir_d and self.is_collision(point_r)) or
                (dir_u and self.is_collision(point_l)) or
                (dir_r and self.is_collision(point_u)) or
                (dir_l and self.is_collision(point_d))),
            int(dir_l),
            int(dir_r),
            int(dir_u),
            int(dir_d),
            int(self.food[0] < head_x),
            int(self.food[0] > head_x),
            int(self.food[1] < head_y),
            int(self.food[1] > head_y),
        ]
        return state

    def _render(self) -> None:
        if self.display is None:
            return
        self.draw(self.display)

    def draw(self, surface: pygame.Surface) -> None:
        """Draw the game onto a Pygame surface (640x480 or compatible)."""
        surface.fill((0, 0, 0))

        for position in self.snake:
            pygame.draw.rect(
                surface,
                (0, 255, 0),
                pygame.Rect(
                    position[0],
                    position[1],
                    self.block_size,
                    self.block_size,
                ),
            )
            pygame.draw.rect(
                surface,
                (0, 180, 0),
                pygame.Rect(
                    position[0] + 4,
                    position[1] + 4,
                    self.block_size - 8,
                    self.block_size - 8,
                ),
            )

        pygame.draw.rect(
            surface,
            (255, 0, 0),
            pygame.Rect(
                self.food[0],
                self.food[1],
                self.block_size,
                self.block_size,
            ),
        )

        font = pygame.font.Font(None, 32)
        text = font.render(f"Score: {self.score}", True, (255, 255, 255))
        surface.blit(text, (10, 10))
