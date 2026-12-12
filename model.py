from typing import Iterable, List, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class Linear_QNet(nn.Module):
    def __init__(self, input_size: int = 11, hidden_size: int = 256, output_size: int = 3) -> None:
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.linear1(x))
        return self.linear2(x)

    def forward_with_activations(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return hidden ReLU activations and output Q-values."""
        hidden = torch.relu(self.linear1(x))
        q_values = self.linear2(hidden)
        return hidden, q_values

    def save(self, file_name: str = "model.pth") -> None:
        torch.save(self.state_dict(), file_name)


class QTrainer:
    def __init__(
        self,
        model: Linear_QNet,
        learning_rate: float = 0.001,
        gamma: float = 0.9,
    ) -> None:
        self.model = model
        self.gamma = gamma
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        self.last_loss = 0.0

    def train_step(
        self,
        state: Union[np.ndarray, Sequence[Sequence[float]], torch.Tensor],
        action: Union[np.ndarray, Sequence[Sequence[int]], torch.Tensor],
        reward: Union[List[float], np.ndarray, torch.Tensor, float],
        next_state: Union[np.ndarray, Sequence[Sequence[float]], torch.Tensor],
        done: Union[List[bool], np.ndarray, torch.Tensor, bool],
    ) -> None:
        state_tensor = torch.as_tensor(state, dtype=torch.float)
        next_state_tensor = torch.as_tensor(next_state, dtype=torch.float)
        action_tensor = torch.as_tensor(action, dtype=torch.long)
        reward_tensor = torch.as_tensor(reward, dtype=torch.float)
        if isinstance(done, bool) or isinstance(done, np.bool_):
            done_tensor = torch.tensor([bool(done)], dtype=torch.bool)
        elif isinstance(done, torch.Tensor):
            done_tensor = done.detach().to(dtype=torch.bool).reshape(-1)
        else:
            done_tensor = torch.tensor([bool(value) for value in done], dtype=torch.bool)

        if state_tensor.dim() == 1:
            state_tensor = state_tensor.unsqueeze(0)
            next_state_tensor = next_state_tensor.unsqueeze(0)
            action_tensor = action_tensor.unsqueeze(0)
            reward_tensor = reward_tensor.unsqueeze(0)
            done_tensor = done_tensor.unsqueeze(0)

        batch_size = state_tensor.shape[0]
        predicted = self.model(state_tensor)
        target = predicted.detach().clone()

        next_q = self.model(next_state_tensor).detach().max(dim=1)[0]
        target_for_action = reward_tensor.reshape(-1)
        target_for_action = torch.where(
            done_tensor.reshape(-1),
            target_for_action,
            target_for_action + self.gamma * next_q,
        )

        action_indices = action_tensor.argmax(dim=1) if action_tensor.dim() > 1 else action_tensor.reshape(-1)
        target[torch.arange(batch_size), action_indices] = target_for_action

        self.optimizer.zero_grad()
        loss = self.criterion(target, predicted)
        loss.backward()
        self.optimizer.step()
        self.last_loss = float(loss.item())
