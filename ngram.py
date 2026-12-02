from collections import Counter


class NGramModel:

    def __init__(self, max_n=10):
        self.max_n = max_n
        self.counts = {}     # context -> Counter of the words that came next
        self.vocab = set()

    def train(self, sequences):
        for tokens in sequences:
            for i in range(len(tokens)):
                word = tokens[i]
                self.vocab.add(word)

                # count this word after the last 0, 1, 2, ... words before it
                for size in range(self.max_n):
                    if size > i:
                        break
                    context = tuple(tokens[i - size:i])
                    if context not in self.counts:
                        self.counts[context] = Counter()
                    self.counts[context][word] += 1

    def probability(self, history, word, n):
        # Laplace smoothing: (count + 1) / (total + vocab size)
        size = min(n - 1, len(history))   # can't use more words than we have
        context = tuple(history[len(history) - size:])
        seen = self.counts.get(context, Counter())
        return (seen[word] + 1) / (sum(seen.values()) + len(self.vocab))

    def predict(self, history, n, k=5):
        # words never seen in training become <UNK>
        known_history = []
        for word in history:
            if word in self.vocab:
                known_history.append(word)
            else:
                known_history.append("<UNK>")

        suggestions = []

        # backoff: try the last n-1 words, then fewer, down to 0
        for size in range(min(n - 1, len(known_history)), -1, -1):
            context = tuple(known_history[len(known_history) - size:])
            if context not in self.counts:
                continue

            for word, count in self.counts[context].most_common(k * 2):
                if word != "<UNK>" and word not in suggestions:
                    suggestions.append(word)

            if len(suggestions) >= k:
                break

        return suggestions[:k]