import pickle
from preprocess import code_to_words, replace_rare
from ngram import NGramModel

train_files = open("data/splits/train.txt").read().splitlines()
codes = []
for path in train_files:
    with open(path, encoding="utf-8") as f:
        codes.append(f.read())
print("Training files:", len(codes))

word_seqs = replace_rare([code_to_words(code) for code in codes])
letter_seqs = replace_rare([list(code) for code in codes])

word_model = NGramModel(max_n=10)
word_model.train(word_seqs)
print("Word model trained. Vocabulary:", len(word_model.vocab))

letter_model = NGramModel(max_n=10)
letter_model.train(letter_seqs)
print("Letter model trained. Vocabulary:", len(letter_model.vocab))

with open("word_model.pkl", "wb") as f:
    pickle.dump(word_model, f)
with open("letter_model.pkl", "wb") as f:
    pickle.dump(letter_model, f)
print("Saved both models")