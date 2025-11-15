from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Sequence, TypeVar, Type

T = TypeVar("T", bound="BaseGame")


class BaseGame(ABC):
    """
    Abstract base class for games driven by a numeric game_state and
    a fixed number of normalized moves in [0, 1].

    Conventions:
      - game_state: list of numbers (binary and/or quantitative).
      - moves: integer number of move parameters.
      - move() takes a length-`moves` array of floats in [0, 1].
      - Binary moves are rounded to 0/1 by default.
      - Non-binary moves stay in [0, 1] and can be further mapped
        by subclasses.
    """

    # Number of move parameters for this game (must be set by subclass).
    moves: int
    states: int
    
    # For each move parameter, whether it is binary.
    # Must be a sequence of length `moves` if used.
    binary_moves: Sequence[bool] | None = None

    def __init__(self, game_state: Sequence[float]) -> None:
        self.game_state: List[float] = list(game_state)

    # ---------- Construction ----------

    @classmethod
    @abstractmethod
    def new_game(cls: Type[T]) -> T:
        """
        Return a new game instance in its starting state.
        Usage: MyGame.new_game()
        """

    # ---------- Core game API ----------

    def move(self, actions: Sequence[float]) -> None:
        """
        Apply a move to the game.

        :param actions: sequence of length `self.moves`, each in [0, 1].
        """
        if len(actions) != self.moves:
            raise ValueError(
                f"Expected {self.moves} actions, got {len(actions)}"
            )

        # Clamp to [0, 1]
        normalized = [min(1.0, max(0.0, float(a))) for a in actions]

        # Map normalized actions into game-specific move space
        mapped = self._map_actions(normalized)

        # Apply the mapped move to the game_state
        self._apply_move(mapped)

    def _map_actions(self, normalized: List[float]) -> List[float]:
        """
        Default mapping from normalized [0, 1] actions to internal move values.

        - Binary moves: rounded to {0.0, 1.0}.
        - Non-binary moves: left as-is in [0, 1].

        Subclasses can override this entirely if they need more complex
        mappings (e.g., mapping to integer ranges or continuous ranges).
        """
        if self.binary_moves is None:
            # No metadata provided; leave everything as-is.
            return normalized

        if len(self.binary_moves) != self.moves:
            raise ValueError(
                "binary_moves length must match `moves`"
            )

        mapped: List[float] = []
        for x, is_binary in zip(normalized, self.binary_moves):
            if is_binary:
                mapped.append(1.0 if x >= 0.5 else 0.0)
            else:
                mapped.append(x)
        return mapped

    @abstractmethod
    def _apply_move(self, mapped_actions: Sequence[float]) -> None:
        """
        Apply a move (already mapped from [0, 1]) to the internal game_state.
        Implement the actual game rules here.
        """

    # ---------- Scoring ----------

    @abstractmethod
    def score(self) -> float:
        """
        Return the final score of the game if it is over, otherwise 0.

        For win/loss games:
          - +1 for a win
          - -1 for a loss
          -  0 if the game is not yet over
        """

    def score_hint(self) -> float:
        """
        Heuristic estimate of the current position's value.

        Defaults to the exact score(); subclasses can override with a
        better heuristic (e.g., material balance in checkers).
        """
        return self.score()
    
    def pretty_print(self) -> None:
        """
        Default pretty-printer.
        Subclasses should override for custom layout.
        """
        print(self.__class__.__name__)
        print("game_state:", self.game_state)
        print("score:", self.score())
        print("hint:", self.score_hint())
