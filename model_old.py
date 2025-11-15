# model.py

from __future__ import annotations
from typing import Optional, Sequence, Type
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# If you have a named BaseGame class, import it; we only rely on its interface.
# from base_game import BaseGame

class _Net(nn.Module):
    """
    Simple MLP:
      input_dim = game_cls.states
      output_dim = game_cls.moves + 1
    First `moves` outputs are move scores in [0,1].
    Last output is a scalar value estimate in [-1,1].
    """
    def __init__(self, input_dim: int, moves: int, hidden: int = 64):
        super().__init__()
        self.input_dim = input_dim
        self.moves = moves
        self.output_dim = moves + 1

        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc_out = nn.Linear(hidden, self.output_dim)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, input_dim)
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        out = self.fc_out(h)  # (B, moves + 1)
        return out


class Model:
    """
    Generic model for a BaseGame subclass.

    - Builds a neural net with:
        input size  = game_cls.states
        output size = game_cls.moves + 1
      First `moves` outputs -> move scores in [0,1].
      Last output          -> value estimate in [-1,1].

    - If weights are provided, load them; else random init.
    - Can:
        * make a move on a given game instance
        * perform TD(0)-style reinforcement learning:
            - If game ended: target = game.score()  (win/loss/tie)
            - If not ended:  target = value(new_state)  (bootstrapped)
        * save/load weights from file.
    """

    def __init__(
        self,
        game_cls: Type,                  # subclass of BaseGame
        weights_path: Optional[str] = None,
        lr: float = 1e-3,
        gamma: float = 1.0,              # discount factor (1.0 is fine for TicTacToe)
        device: Optional[str] = None,
    ) -> None:
        self.game_cls = game_cls
        self.states = int(game_cls.states)
        self.moves = int(game_cls.moves)
        self.gamma = gamma

        if device is None:
            #device = "cuda" if torch.cuda.is_available() else "cpu"
            device = 'cpu'
        self.device = torch.device(device)

        self.net = _Net(self.states, self.moves).to(self.device)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=lr)

        # For online TD updates
        self._prev_state: Optional[Tensor] = None
        self._prev_value: Optional[Tensor] = None
        self._prev_done: bool = False

        if weights_path is not None:
            self.load(weights_path)

    # ------------------------------------------------------------------
    # Core forward / prediction
    # ------------------------------------------------------------------
    def _state_to_tensor(self, game_state: Sequence[float]) -> Tensor:
        x = torch.tensor(game_state, dtype=torch.float32, device=self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)  # (1, states)
        return x

    @torch.no_grad()
    def predict(self, game_state: Sequence[float]) -> tuple[list[float], float]:
        """
        Given a raw game_state, return:
          - move_scores: length `moves`, each in [0,1]
          - value: scalar in [-1,1]
        (No gradients; use for inference.)
        """
        self.net.eval()
        x = self._state_to_tensor(game_state)  # (1, states)
        out = self.net(x)[0]  # (moves+1,)
        move_logits = out[:-1]
        value_logit = out[-1]
        move_scores = torch.sigmoid(move_logits)        # (moves,)
        value = torch.tanh(value_logit)                 # scalar
        return move_scores.cpu().tolist(), float(value.cpu().item())

    def _forward_with_grad(self, game_state: Sequence[float]) -> tuple[Tensor, Tensor]:
        """
        Forward pass with gradients:
          returns (move_scores, value) as tensors.
          move_scores: (moves,) in [0,1]
          value: scalar tensor in [-1,1]
        """
        self.net.train()
        x = self._state_to_tensor(game_state)  # (1, states)
        out = self.net(x)[0]  # (moves+1,)
        move_logits = out[:-1]
        value_logit = out[-1]
        move_scores = torch.sigmoid(move_logits)  # (moves,)
        value = torch.tanh(value_logit)           # scalar
        return move_scores, value

    # ------------------------------------------------------------------
    # Acting + learning
    # ------------------------------------------------------------------
    def make_move(
        self,
        game,
        learning: bool = True,
    ) -> None:
        """
        1. Optionally perform a TD update using the transition from the
           previous state to *current* state.
        2. Run the model on the current game_state to get move scores + value.
        3. Call game.move(move_scores).
        4. After the move, if learning=True, store current state/value as the
           "previous" for the next step.

        IMPORTANT:
        - This method assumes:
            * game.game_state is up to date before the move
            * game.score() returns:
                -1: loss (for *whoever the game defines*),
                 0: ongoing or tie,
                +1: win.
          For training, we treat any nonzero score immediately after the move
          as terminal with that reward.
        """
        # -------------------------
        # 1. TD update for previous transition (prev_state -> current_state)
        # -------------------------
        if learning and self._prev_state is not None and not self._prev_done:
            # Current state's value (bootstrap)
            with torch.no_grad():
                _, curr_value = self._forward_with_grad(game.game_state)
            # TD target for previous state
            # reward is assumed 0 for non-terminal previous step; final reward is
            # handled at the step where the game ends.
            reward = 0.0
            target = reward + self.gamma * curr_value.detach()
            td_error = target - self._prev_value
            loss = td_error.pow(2)

            self.optim.zero_grad()
            loss.backward()
            self.optim.step()

        # -------------------------
        # 2. Get move_scores & value for current state
        # -------------------------
        move_scores, value = self._forward_with_grad(game.game_state)

        # -------------------------
        # 3. Apply move to the game
        #    We pass the raw move_scores; the game's _map_actions or wrapper
        #    is responsible for mapping them to a concrete move.
        # -------------------------
        actions = move_scores.detach().cpu().tolist()
        game.move(actions)

        # -------------------------
        # 4. Check if the game ended; if so, learn from final outcome.
        # -------------------------
        done_reward: float = float(game.score())
        done = (done_reward != 0.0)  # you can refine this if you have a better terminal test

        if learning and done:
            # Final TD update: target is the final reward, no bootstrap.
            # The "previous" state is the one we just evaluated (value).
            target = torch.tensor(done_reward, dtype=torch.float32, device=self.device)
            td_error = target - value
            loss = td_error.pow(2)
            self.optim.zero_grad()
            loss.backward()
            self.optim.step()

            # Mark that we're done; no further updates from this state.
            self._prev_state = None
            self._prev_value = None
            self._prev_done = True
        else:
            # Store current as "previous" for the next call
            if learning:
                self._prev_state = self._state_to_tensor(game.game_state).detach()
                self._prev_value = value.detach()
                self._prev_done = False

    def reset_episode(self) -> None:
        """
        Reset stored previous state/value. Call this when starting a new game.
        """
        self._prev_state = None
        self._prev_value = None
        self._prev_done = False

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """
        Save model parameters (and minimal metadata) to a file.
        """
        data = {
            "state_dict": self.net.state_dict(),
            "states": self.states,
            "moves": self.moves,
        }
        torch.save(data, path)

    def load(self, path: str) -> None:
        """
        Load model parameters from a file.
        Assumes same architecture (same game_cls.states and game_cls.moves).
        """
        data = torch.load(path, map_location=self.device)
        state_dict = data.get("state_dict", data)
        self.net.load_state_dict(state_dict)
