# Snake AI

A Deep Q-Network that learns to play Snake with Pygame and PyTorch.

## Setup

From the project root:

```bash
python -m pip install -r requirements.txt
```

## Train

Runs without rendering for faster training:

```bash
python agent.py
```

Optional rendering and FPS settings are configurable in `train()`:

```python
python -c "from agent import train; train(render=True, fps=40)"
```

The best model is saved to `model.pth` whenever a new record is reached.

## Live dashboard

Training and playback use a single 1280x720 Pygame window:

- Left: Snake game
- Right: live 11 -> 256 -> 3 network visualization
- Bottom: score, mean, epsilon, reward, FPS, epsilon bar, and charts

Controls:

| Key | Action |
|---|---|
| SPACE | Pause/resume |
| UP / DOWN | Increase/decrease FPS from 5 to 5000 |
| V | Toggle the dashboard visualization |
| S | Save `model.pth` immediately |
| ESC | Quit |

## Play with a trained model

```bash
python play.py
```
