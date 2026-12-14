# Mini-Copilot: Next-Word Prediction for Python Code

Mini-Copilot predicts the next word while you write Python code, like a very simple version of GitHub Copilot's autocomplete. It compares three kinds of models:

- **Word n-gram models** (n = 1 to 10), which predict the next token (keyword, name, symbol)
- **Letter n-gram models** (n = 1 to 10), which predict one character at a time and build up a word
- **An AST model**, which takes the word model's top guesses and keeps only the ones that are valid Python syntax

## Project status

| Planned feature (from the weekly plan) | Status | Files |
|---|---|---|
| Dataset of 10+ projects, 70/30 split | Done | `prep.py`, `SOURCES.md`, `data/splits/` |
| Letter and word n-grams, n = 1–10, with smoothing | Done | `preprocess.py`, `ngram.py`, `train.py` |
| Evaluation: accuracy and edit distance | Done | `evaluate.py`, `results/results.csv` |
| AST model with error-tolerant syntax check | Done | `syntax_check.py`, `evaluate_ast.py`, `results/ast_results.csv` |
| Model in a text editor, swap in a second model | Done (changed) | `editor.py` |
| Unit tests | Done | `test_project.py` |

**Changes from the plan:**
- The plan was a Sublime Text plugin. I built a simple tkinter editor instead, because a plugin runs on Sublime's own Python and can't easily load the large models.
- The plan mentioned the `parso` library. The syntax check uses Python's built-in `ast` instead, filling in missing tokens (closing brackets, `: pass`) before parsing.

## Dataset

10 open-source Python projects from GitHub. Each project's URL is found in sources.md.

- Files with syntax errors or fewer than 10 lines were removed.
- The remaining files were split **by file** into 70% training (1,549 files) and 30% testing, using `random.seed(42)`.
- The downloaded projects are not included in this repo because of their size. The file lists for the split are in `data/splits/`.

## Files

| File | What it does |
|---|---|
| `prep.py` | Cleans the downloaded projects and makes the 70/30 split |
| `preprocess.py` | Turns code into word tokens; replaces rare words with `<UNK>` |
| `ngram.py` | The n-gram model: counting, Laplace smoothing, backoff and top-5 prediction |
| `train.py` | Trains the word and letter models and saves them as `.pkl` files |
| `test_model.py` | Quick demo of predictions on example code |
| `evaluate.py` | Tests the word and letter models on 2,000 test points |
| `syntax_check.py` | Checks whether a suggestion is valid Python syntax |
| `evaluate_ast.py` | Tests the AST model against the word model |
| `results/` | Result tables (`.csv`) and graphs (`.png`) |
| `test_project.py` | Unit tests for preprocessing, the n-gram model and the syntax checker |
| `editor.py` | Simple text editor with live suggestions and a switch between the word, letter and AST models (`python editor.py`) |

## How to run

**Requirements:** Python 3.10 or newer, and git.

1. Install the libraries:

   python -m pip install rapidfuzz pandas matplotlib

2. Download the projects listed in `SOURCES.md` into `data/repos/`, for example:

   cd data/repos
   git clone --depth 1 https://github.com/psf/requests

3. Clean the data and make the split. This step can be skipped if you keep the provided `data/splits/` lists and clone the same project versions.

   python prep.py

4. Train the models. **This must run first**, because the trained models are not in the repo:

   python train.py

5. Try the models:

   python test_model.py

6. Run the evaluations (takes a few minutes):

   python evaluate.py
   python evaluate_ast.py

   The results are saved in `results/`.

7. Run the unit tests:
   python test_project.py -v

8. Open the editor:
   ```
   python editor.py
   ```
   Type Python code in the box. The top 5 suggestions appear on the right.
   - **Tab** inserts the highlighted suggestion
   - **Ctrl + Up / Down** moves the highlight (or double-click a suggestion)
   - Use the buttons on the right to switch between the word, letter and AST models

## Results

Tested on 2,000 random spots in the test files, the same spots for every model.

| Model | Best n | Top-1 accuracy | Top-5 accuracy | Normalized edit distance |
|---|---|---|---|---|
| Word n-gram | 6–10 | 55.3–56.7% | 75.1–75.4% | 0.40–0.41 |
| Letter n-gram | 10 | 44.0% | 67.9% | 0.51 |
| AST (word n-gram + syntax filter) | 6 | 55.7% | 75.2% | 0.41 |

- The word model improves quickly up to n = 3, then levels off from about n = 6 because long contexts are rare in a small dataset (data sparseness).
- The letter model keeps improving up to n = 10 but stays behind the word model.
- Full results for every n are in `results/results.csv` and `results/ast_results.csv`.
- The AST model keeps only suggestions that are valid Python syntax. It is more accurate than the word model at every n, with the biggest gains at low n (top-1 at n = 1: 10.2% → 17.8%).
- Its first guess is valid syntax 98.75% of the time, compared with about 95% for the word model.
- **Best model: AST with n = 6.** Accuracy is about the same as the word model at n = 6, but its suggestions are more often valid code.

## Testing

**Test data:** the 30% test split, listed in `data/splits/test.txt` (files from the projects in `SOURCES.md`). The models never saw these files during training.

| Test | What it checks | Pass criteria | Result |
|---|---|---|---|
| Unit tests (`test_project.py`) | Tokenizing, `<UNK>`, n-gram prediction, backoff, Laplace smoothing, syntax checker | All tests pass | 17/17 passed |
| Model evaluation (`evaluate.py`, `evaluate_ast.py`) | Top-1 and top-5 accuracy, edit distance, syntax validity, speed | Measured on 2,000 random test points (`random.seed(42)`), same points for every model | `results/*.csv` and graphs |
| Editor (manual) | Suggestions appear while typing; Tab inserts; switching models works | Tried with all three models |fit project needs|

## Methods for unseen words

- Words seen fewer than 2 times in training are replaced with `<UNK>`, so the model learns how to handle new words.
- **Backoff:** if a context was never seen, the model tries a shorter one.
- **Laplace smoothing:** (count + 1) / (total + vocabulary size), so no word gets a probability of zero.

## Known bugs and limitations

- **Prediction ranks by counts, not smoothed probabilities.** `probability()` (Laplace smoothing) is implemented but not called by `predict()`, because adding 1 to every count does not change the ranking.
- **The letter model learns from comments and docstrings**, so it sometimes predicts English words (for example, "of" after " o").
- **New variable names can't be predicted exactly**, because the model only suggests words it saw in training. Edit distance gives partial credit.
- **Strings are replaced with `<STR>`**, so the model never suggests actual string contents.
- **Memory:** the letter model needs a lot of memory to train. If it runs out, train it on fewer files in `train.py`.
- **Editor:** the letter model takes a few seconds to load the first time it is selected.
- **Editor:** suggestions only use the code before the cursor, not code after it.
- **Editor:** the AST check can lag slightly on very long lines.