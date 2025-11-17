# training.py

import os
import random
from typing import List
from concurrent.futures import ProcessPoolExecutor, as_completed

from model import Model
from tictactoe import TicTacToe


def is_board_full(game_state: List[float]) -> bool:
    """
    TicTacToe-specific: first 9 bits = current player, second 9 bits = opponent.
    A cell is empty if both bits are 0. Board is full if no cell is empty.
    """
    curr = game_state[0:9]
    opp = game_state[9:18]
    for i in range(9):
        if curr[i] == 0.0 and opp[i] == 0.0:
            return False
    return True



def tournament(players, learning=True, count=1000, show=False):
    wins = 0
    loss = 0
    draw = 0
        
    turn = 0
    for i in range(count):
        # Play until win or draw
        # New game
        game = TicTacToe.new_game()
        
        # Reset episode memory for all models
        for m in players:
            m.reset_episode()
            
        while True:
            current_player = players[turn]
            idx,value=current_player.make_move(game, learning=learning)

            if show and i==0:
                print(idx, value)
                game.pretty_print()
            
            score = float(game.score())
            full = is_board_full(game.game_state)
            
            if abs(score) == 1.0 or full:
                # Game over
                if score > 0.0:
                    wins += 1
                elif score < 0.0:
                    loss += 1
                else:
                    draw += 1

                if learning:
                    if score<0:
                        # we only lost because of an illegal move, only penalize the last move
                        players[turn].add_to_batch(0.0, True)
                    else:
                        players[turn].add_to_batch(score)
                        players[1-turn].add_to_batch(-score)
                        
                break

            # Switch player
            turn = 1 - turn
        learning = True
    if learning:
        players[0].train_batch()
        players[1].train_batch()
    return (wins, draw, loss)
        
def main() -> None:
    os.makedirs("models", exist_ok=True)

    # Create a few models with different random initial networks
    NUM_MODELS = 6
    models: List[Model] = [Model(TicTacToe, 16) for _ in range(NUM_MODELS)]

    wins = 0
    loss = 0
    draw = 0
    
    try:
        while True:
            # Pick two distinct models to play
            players = random.sample(models, 2)
            #players=models[:2]
            tournament(players, learning=True, count=1000)
            w,d,l = tournament(players, learning=False, count=100, show=True)

            wins += w
            loss += l
            draw += d
            print(wins, draw, loss, w, d, l)
    except KeyboardInterrupt:
        # On Ctrl-C, save all models quietly
        for i, m in enumerate(models):
            path = os.path.join("models", f"model_{i}.pt")
            m.save(path)



if __name__ == "__main__":
    main()
