import ast
import io
import tokenize
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)

OPENERS = {"(": ")", "[": "]", "{": "}"}

# added inside open brackets, to finish an unfinished expression
FILLERS = ["", " x", "=x", " in x", " x in x", ": x", " x else x"]

# added at the end, to finish an unfinished statement
ENDINGS = ["", " pass", ": pass", " x: pass", " in x: pass", "(): pass",
           " x(): pass", " import x", " x import x", "\ndef f(): pass",
           " pass\nexcept: pass", ": pass\nexcept: pass"]


def statement_starts(code):
    """Find where each statement starts in a file."""
    lines = io.StringIO(code).readlines()
    line_starts = [0]
    for line in lines:
        line_starts.append(line_starts[-1] + len(line))

    starts = []
    new_statement = True
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.NEWLINE:
                new_statement = True
            elif tok.type in (tokenize.NL, tokenize.COMMENT, tokenize.INDENT,
                              tokenize.DEDENT, tokenize.ENDMARKER):
                continue
            elif new_statement:
                row, col = tok.start
                starts.append(line_starts[row - 1] + col)
                new_statement = False
    except Exception:
        pass
    return starts


def missing_brackets(code):
    """Return the closing brackets needed to close every open bracket."""
    stack = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.OP:
                if tok.string in OPENERS:
                    stack.append(OPENERS[tok.string])
                elif tok.string in ")]}" and stack:
                    stack.pop()
    except Exception:
        pass
    return "".join(reversed(stack))


def is_valid(statement, suggestion):
    """True if the statement being typed + the suggestion can be finished into valid Python."""
    code = statement + suggestion

    # else/elif/except/finally need a block before them
    first_word = code.split(" ")[0].split(":")[0]
    if first_word in ("else", "elif"):
        header = "if x: pass\n"
    elif first_word in ("except", "finally"):
        header = "try: pass\n"
    else:
        header = ""

    # fill in the missing pieces in different ways; valid if any of them parses
    for filler in FILLERS:
        start = code + filler
        closed = start + missing_brackets(start)
        for ending in ENDINGS:
            try:
                ast.parse(header + closed + ending)
                return True
            except SyntaxError:
                pass
    return False