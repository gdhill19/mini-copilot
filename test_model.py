import pickle
from preprocess import code_to_words

word_model = pickle.load(open("word_model.pkl", "rb"))
letter_model = pickle.load(open("letter_model.pkl", "rb"))

#quick test of the models

history = code_to_words("for i in")
if history and history[-1] == "<NEWLINE>":
    history = history[:-1]
for n in [1, 2, 3, 5, 10]:
    print("word n =", n, word_model.predict(history, n))

history = list("import o")
for n in [1, 3, 5, 10]:
    print("letter n =", n, letter_model.predict(history, n))