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


def code_to_words_with_offsets(code):
    # same as code_to_words, but also saves where each word starts

    # find where each line starts
    lines = io.StringIO(code).readlines()
    line_starts = [0]
    for line in lines:
        line_starts.append(line_starts[-1] + len(line))

    result = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type in (tokenize.COMMENT, tokenize.NL, tokenize.INDENT,
                            tokenize.DEDENT, tokenize.ENDMARKER):
                continue
            elif tok.type == tokenize.NEWLINE:
                word = "<NEWLINE>"
            elif tok.type == tokenize.STRING:
                word = "<STR>"
            else:
                word = tok.string

            # position of the word in the code
            row, col = tok.start
            offset = line_starts[row - 1] + col
            result.append((word, offset))
    except Exception:
        pass
    return result