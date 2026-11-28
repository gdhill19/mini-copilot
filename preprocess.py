import tokenize
import io
from collections import Counter


def code_to_words(code):
    words = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type in (tokenize.COMMENT, tokenize.NL, tokenize.INDENT,
                            tokenize.DEDENT, tokenize.ENDMARKER):
                continue
            elif tok.type == tokenize.NEWLINE:
                words.append("<NEWLINE>")
            elif tok.type == tokenize.STRING:
                words.append("<STR>")
            else:
                words.append(tok.string)
    except Exception:
        pass   # unfinished code: keep the words found so far
    return words


def replace_rare(sequences, min_count=2):
    counts = Counter()
    for seq in sequences:
        counts.update(seq)

    new_sequences = []
    for seq in sequences:
        new_seq = []
        for word in seq:
            if counts[word] >= min_count:
                new_seq.append(word)
            else:
                new_seq.append("<UNK>")
        new_sequences.append(new_seq)
    return new_sequences