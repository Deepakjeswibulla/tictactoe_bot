from flask import Flask, render_template, request, jsonify
from q_learning_tictactoe import TicTacToeQLearningAgent, check_winner
import time
import random
import uuid

app = Flask(__name__)

agent = TicTacToeQLearningAgent()
agent.load_q_table()

games = {}

def random_move(board):
    available = [i for i, v in enumerate(board) if v == ' ']
    return random.choice(available) if available else None

def minimax(board, player):
    winner = check_winner(board)
    if winner == 'X':
        return -1, None
    elif winner == 'O':
        return 1, None
    elif winner == 'Draw':
        return 0, None

    moves = [i for i, v in enumerate(board) if v == ' ']

    if player == 'O': 
        best_score = -float('inf')
        best_move = None
        for move in moves:
            board[move] = player
            score, _ = minimax(board, 'X')
            board[move] = ' '
            if score > best_score:
                best_score = score
                best_move = move
        return best_score, best_move
    else:  
        best_score = float('inf')
        best_move = None
        for move in moves:
            board[move] = player
            score, _ = minimax(board, 'O')
            board[move] = ' '
            if score < best_score:
                best_score = score
                best_move = move
        return best_score, best_move

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/new_game', methods=['POST'])
def new_game():
    data = request.json or {}
    difficulty = data.get('difficulty', 'hard')
    game_id = str(uuid.uuid4())
    games[game_id] = {
        'board': [' '] * 9,
        'difficulty': difficulty,
        'finished': False
    }
    return jsonify({'game_id': game_id, 'board': games[game_id]['board']})

@app.route('/user_move', methods=['POST'])
def user_move():
    data = request.json
    game_id = data['game_id']
    user_pos = int(data['position'])

    game = games.get(game_id)
    if not game:
        return jsonify({'error': 'Invalid game ID'}), 400

    if game['finished']:
        return jsonify({'error': 'Game finished. Start new game.'}), 400

    board = game['board']
    difficulty = game['difficulty']

    if user_pos < 0 or user_pos > 8 or board[user_pos] != ' ':
        return jsonify({'error': 'Invalid move'}), 400

    # User move
    board[user_pos] = 'X'

    winner = check_winner(board)
    if winner:
        game['finished'] = True
        return jsonify({'board': board, 'winner': winner, 'bot_move': None})

    # Delay before bot move (1 second)
    time.sleep(0.5)

    # Bot move based on difficulty
    bot_pos = None
    if difficulty == 'easy':
        bot_pos = random_move(board)
    elif difficulty == 'medium':
        state = ''.join(board)
        bot_pos = agent.choose_action(state)
    else:  # hard
        _, bot_pos = minimax(board, 'O')

    if bot_pos is not None:
        board[bot_pos] = 'O'

    winner = check_winner(board)
    if winner:
        game['finished'] = True

    return jsonify({'board': board, 'winner': winner, 'bot_move': bot_pos})

if __name__ == '__main__':
    app.run(debug=True)