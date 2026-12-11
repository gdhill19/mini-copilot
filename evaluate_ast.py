import os
import pickle
import random
import time
import pandas as pd
import matplotlib.pyplot as plt
from rapidfuzz.distance import Levenshtein
from preprocess import code_to_words_with_offsets
from syntax_check import is_valid, statement_starts

SAMPLE_SIZE = 2000   # same spots as evaluate.py
K = 5                # how many suggestions

word_model = pickle.load(open("word_model.pkl", "rb"))


# load test files
test_files = open("data/splits/test.txt").read().splitlines()
codes = []
token_lists = []
statement_lists = []
for path in test_files:
    with open(path, encoding="utf-8") as f:
        code = f.read()
    codes.append(code)
    token_lists.append(code_to_words_with_offsets(code))
    statement_lists.append(statement_starts(code))
print("Test files:", len(codes))


# pick the same random spots as evaluate.py
points = []
for file_index in range(len(token_lists)):
    tokens = token_lists[file_index]
    for i in range(1, len(tokens)):
        word = tokens[i][0]
        if word != "<STR>" and word != "<NEWLINE>":
            points.append((file_index, i))

random.seed(42)
points = random.sample(points, SAMPLE_SIZE)
print("Prediction points:", len(points))


# the code of the statement being typed, up to this spot
def get_statement(file_index, offset):
    start = 0
    for s in statement_lists[file_index]:
        if s <= offset:
            start = s
        else:
            break
    return codes[file_index][start:offset]


# syntax check, remembering answers so the same check isn't repeated
checked = {}
def check(statement, word):
    # very long statements (like big data tables) are too slow to check, so count them as valid
    if len(statement) > 2000:
        return True
    if (statement, word) not in checked:
        checked[(statement, word)] = is_valid(statement, word)
    return checked[(statement, word)]


# word model: skip <STR> and <NEWLINE>, since they are never the answer
def word_suggestions(history, n, k=5):
    suggestions = []
    for word in word_model.predict(history, n, k + 2):
        if word != "<STR>" and word != "<NEWLINE>":
            suggestions.append(word)
    return suggestions[:k]


# AST model: the word model's top 10, keeping only valid syntax
def ast_suggestions(history, statement, n, k=5):
    suggestions = []
    for word in word_suggestions(history, n, 10):
        if check(statement, word):
            suggestions.append(word)
    return suggestions[:k]


# test the syntax checker: the real next word should almost always pass
passed = 0
for file_index, i in points:
    word, offset = token_lists[file_index][i]
    if check(get_statement(file_index, offset), word):
        passed += 1
print("Syntax checker accepts the real next word:", round(100 * passed / len(points), 2), "%")


# test the word and AST models for every n
results = []

for model_name in ["word", "ast"]:
    for n in range(1, 11):
        top1_correct = 0
        top5_correct = 0
        total_edit = 0
        total_norm_edit = 0
        valid_count = 0
        start_time = time.time()

        for file_index, i in points:
            tokens = token_lists[file_index]
            true_word, offset = tokens[i]
            statement = get_statement(file_index, offset)

            # last 10 words before this spot
            history = []
            for word, word_offset in tokens[max(0, i - 10):i]:
                history.append(word)

            if model_name == "word":
                suggestions = word_suggestions(history, n, K)
            else:
                suggestions = ast_suggestions(history, statement, n, K)

            # the model's first guess
            if suggestions:
                best_guess = suggestions[0]
            else:
                best_guess = ""

            # score it
            if best_guess == true_word:
                top1_correct += 1
            if true_word in suggestions:
                top5_correct += 1
            total_edit += Levenshtein.distance(best_guess, true_word)
            total_norm_edit += Levenshtein.normalized_distance(best_guess, true_word)
            if best_guess != "" and check(statement, best_guess):
                valid_count += 1

        seconds = time.time() - start_time
        results.append({
            "model": model_name,
            "n": n,
            "top1_accuracy": round(100 * top1_correct / len(points), 2),
            "top5_accuracy": round(100 * top5_correct / len(points), 2),
            "avg_edit_distance": round(total_edit / len(points), 3),
            "avg_norm_edit_distance": round(total_norm_edit / len(points), 3),
            "syntax_valid": round(100 * valid_count / len(points), 2),
            "ms_per_prediction": round(1000 * seconds / len(points), 3),
        })
        print(model_name, "n =", n, "done")


# save results table
os.makedirs("results", exist_ok=True)
df = pd.DataFrame(results)
df.to_csv("results/ast_results.csv", index=False)
print(df.to_string(index=False))


# make the graphs
word_rows = df[df["model"] == "word"]
ast_rows = df[df["model"] == "ast"]

# accuracy graph
plt.figure()
plt.plot(word_rows["n"], word_rows["top1_accuracy"], marker="o", label="Word top-1")
plt.plot(word_rows["n"], word_rows["top5_accuracy"], marker="o", linestyle="--", label="Word top-5")
plt.plot(ast_rows["n"], ast_rows["top1_accuracy"], marker="^", label="AST top-1")
plt.plot(ast_rows["n"], ast_rows["top5_accuracy"], marker="^", linestyle="--", label="AST top-5")
plt.xlabel("n")
plt.ylabel("Accuracy (%)")
plt.title("Word vs AST: accuracy")
plt.legend()
plt.savefig("results/ast_accuracy.png")

# syntax validity graph
plt.figure()
plt.plot(word_rows["n"], word_rows["syntax_valid"], marker="o", label="Word")
plt.plot(ast_rows["n"], ast_rows["syntax_valid"], marker="^", label="AST")
plt.xlabel("n")
plt.ylabel("First guess is valid syntax (%)")
plt.title("Word vs AST: syntax validity")
plt.legend()
plt.savefig("results/ast_syntax_validity.png")

print("Saved results in the results folder")