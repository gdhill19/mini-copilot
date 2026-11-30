import pickle
import random
import time
import pandas as pd
import matplotlib.pyplot as plt
from rapidfuzz.distance import Levenshtein
from preprocess import code_to_words_with_offsets

SAMPLE_SIZE =2000   # how many spots to test
K = 5                # how many suggestions

word_model = pickle.load(open("word_model.pkl", "rb"))
letter_model = pickle.load(open("letter_model.pkl", "rb"))


# load test files
test_files = open("data/splits/test.txt").read().splitlines()
codes = []
token_lists = []
for path in test_files:
    with open(path, encoding="utf-8") as f:
        code = f.read()
    codes.append(code)
    token_lists.append(code_to_words_with_offsets(code))
print("Test files:", len(codes))


# pick random spots to test
points = []
for file_index in range(len(token_lists)):
    tokens = token_lists[file_index]
    for i in range(1, len(tokens)):
        word = tokens[i][0]
        if word != "<STR>" and word != "<NEWLINE>":   # skip strings and line ends
            points.append((file_index, i))

random.seed(42)
points = random.sample(points, SAMPLE_SIZE)
print("Prediction points:", len(points))


# letter model: turn letters into words
def is_name_char(ch):
    return ch.isalnum() or ch == "_"

def letter_suggestions(text_before, n, k=5):
    # get the top first letters, skipping spaces
    first_chars = []
    for ch in letter_model.predict(list(text_before), n, k=10):
        if not ch.isspace():
            first_chars.append(ch)
    first_chars = first_chars[:k]

    # add letters one at a time until the word ends
    words = []
    for ch in first_chars:
        word = ch
        if is_name_char(ch):
            while len(word) < 30:
                context = (text_before + word)[-10:]
                next_char = letter_model.predict(list(context), n, k=1)
                if not next_char or not is_name_char(next_char[0]):
                    break
                word = word + next_char[0]
        words.append(word)
    return words


# test every model and every n
results = []

for model_name in ["word", "letter"]:
    for n in range(1, 11):
        top1_correct = 0
        top5_correct = 0
        total_edit = 0
        total_norm_edit = 0
        start_time = time.time()

        for file_index, i in points:
            tokens = token_lists[file_index]
            true_word = tokens[i][0]

            if model_name == "word":
                # last 10 words before this spot
                history = []
                for word, offset in tokens[max(0, i - 10):i]:
                    history.append(word)
                # skip <STR> and <NEWLINE>, since they are never the answer
                suggestions = []
                for word in word_model.predict(history, n, K + 2):
                    if word != "<STR>" and word != "<NEWLINE>":
                        suggestions.append(word)
                suggestions = suggestions[:K]
            else:
                # last 10 characters before this spot
                offset = tokens[i][1]
                text_before = codes[file_index][max(0, offset - 10):offset]
                suggestions = letter_suggestions(text_before, n, K)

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

        seconds = time.time() - start_time
        results.append({
            "model": model_name,
            "n": n,
            "top1_accuracy": round(100 * top1_correct / len(points), 2),
            "top5_accuracy": round(100 * top5_correct / len(points), 2),
            "avg_edit_distance": round(total_edit / len(points), 3),
            "avg_norm_edit_distance": round(total_norm_edit / len(points), 3),
            "ms_per_prediction": round(1000 * seconds / len(points), 3),
        })
        print(model_name, "n =", n, "done")


# save results table
df = pd.DataFrame(results)
df.to_csv("results/results.csv", index=False)
print(df.to_string(index=False))


# make the graphs
word_rows = df[df["model"] == "word"]
letter_rows = df[df["model"] == "letter"]

# accuracy graph
plt.figure()
plt.plot(word_rows["n"], word_rows["top1_accuracy"], marker="o", label="Word top-1")
plt.plot(word_rows["n"], word_rows["top5_accuracy"], marker="o", label="Word top-5")
plt.plot(letter_rows["n"], letter_rows["top1_accuracy"], marker="s", label="Letter top-1")
plt.plot(letter_rows["n"], letter_rows["top5_accuracy"], marker="s", label="Letter top-5")
plt.xlabel("n")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy vs n")
plt.legend()
plt.savefig("results/accuracy.png")

# edit distance graph
plt.figure()
plt.plot(word_rows["n"], word_rows["avg_norm_edit_distance"], marker="o", label="Word")
plt.plot(letter_rows["n"], letter_rows["avg_norm_edit_distance"], marker="s", label="Letter")
plt.xlabel("n")
plt.ylabel("Normalized edit distance (lower is better)")
plt.title("Edit distance vs n")
plt.legend()
plt.savefig("results/edit_distance.png")

print("Saved results.csv, accuracy.png, edit_distance.png")