import pickle
import tkinter as tk
from preprocess import code_to_words
from syntax_check import is_valid, statement_starts

WORD_N = 6
LETTER_N = 10

# models are loaded the first time they are needed, then kept
loaded = {}

def get_model(name):
    file = "letter_model.pkl" if name == "letter" else "word_model.pkl"
    if file not in loaded:
        print("Loading", file, "...")
        loaded[file] = pickle.load(open(file, "rb"))
        print("Ready")
    return loaded[file]


def is_name_char(ch):
    return ch.isalnum() or ch == "_"


def split_partial(text):
    """Split the text into (text before the current word, the half-typed word)."""
    i = len(text)
    while i > 0 and is_name_char(text[i - 1]):
        i -= 1
    return text[:i], text[i:]


def word_suggestions(before, partial, use_ast, k=5):
    model = get_model("word")
    history = code_to_words(before)
    # tokenize adds a line end at the end of the text; remove it unless the user pressed Enter
    if history and history[-1] == "<NEWLINE>" and not before.endswith("\n"):
        history = history[:-1]

    suggestions = []
    for word in model.predict(history, WORD_N, k=40):
        if word in ("<STR>", "<NEWLINE>"):
            continue
        if word.startswith(partial) and word != partial:
            suggestions.append(word)

    if use_ast:
        # keep only suggestions that are valid syntax
        starts = [s for s in statement_starts(before) if s <= len(before)]
        statement = before[starts[-1]:] if starts else before
        suggestions = [w for w in suggestions if is_valid(statement, w)]

    return suggestions[:k]


def letter_suggestions(before, partial, k=5):
    model = get_model("letter")
    text = before + partial
    first_chars = []
    for ch in model.predict(list(text[-10:]), LETTER_N, k=10):
        if is_name_char(ch):
            first_chars.append(ch)

    suggestions = []
    for ch in first_chars[:k]:
        word = ch
        while len(word) < 30:
            next_char = model.predict(list((text + word)[-10:]), LETTER_N, k=1)
            if not next_char or not is_name_char(next_char[0]):
                break
            word = word + next_char[0]
        suggestions.append(partial + word)
    return suggestions


def get_suggestions(text, model_name):
    before, partial = split_partial(text)
    if model_name == "letter":
        return letter_suggestions(before, partial)
    use_ast = model_name == "ast"
    suggestions = word_suggestions(before, partial, use_ast)
    # the word is already finished (e.g. "self"): suggest what comes after it
    if not suggestions and partial:
        suggestions = word_suggestions(text, "", use_ast)
    return suggestions


# ---------------- the editor window ----------------

def update_suggestions(event=None):
    if event and event.keysym in ("Tab", "Up", "Down"):
        return
    text = editor.get("1.0", "insert")
    box.delete(0, tk.END)
    for word in get_suggestions(text, model_choice.get()):
        box.insert(tk.END, word)
    if box.size() > 0:
        box.selection_set(0)


def accept_suggestion(event=None):
    if box.size() == 0:
        return None   # no suggestion: Tab works normally
    selected = box.curselection()
    word = box.get(selected[0] if selected else 0)
    _, partial = split_partial(editor.get("1.0", "insert"))
    editor.insert("insert", word[len(partial):])
    update_suggestions()
    return "break"    # stop Tab from also inserting a tab


def move_selection(step):
    if box.size() == 0:
        return None
    selected = box.curselection()
    index = (selected[0] if selected else 0) + step
    index = max(0, min(box.size() - 1, index))
    box.selection_clear(0, tk.END)
    box.selection_set(index)
    return "break"


def switch_model():
    name = model_choice.get()
    window.title("Mini-Copilot (loading " + name + " model...)")
    window.update()
    get_model(name)   # load it now if it isn't loaded yet
    window.title("Mini-Copilot (" + name + " model)")
    update_suggestions()
    editor.focus_set()


window = tk.Tk()
window.title("Mini-Copilot (loading word model...)")

editor = tk.Text(window, font=("Consolas", 14), undo=True, width=80, height=25)
editor.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

side = tk.Frame(window)
side.pack(side=tk.RIGHT, fill=tk.Y)

# model switcher
tk.Label(side, text="Model", font=("Arial", 11, "bold")).pack(anchor="w")
model_choice = tk.StringVar(value="word")
for label, value in [("Word n-gram (n=6)", "word"),
                     ("Letter n-gram (n=10)", "letter"),
                     ("AST (word + syntax check)", "ast")]:
    tk.Radiobutton(side, text=label, variable=model_choice, value=value,
                   command=switch_model, font=("Arial", 11)).pack(anchor="w")

# suggestion list
tk.Label(side, text="Suggestions (Tab to accept)", font=("Arial", 11, "bold")).pack(anchor="w", pady=(15, 0))
box = tk.Listbox(side, font=("Consolas", 14), width=22, height=5)
box.pack()

editor.bind("<KeyRelease>", update_suggestions)
editor.bind("<Tab>", accept_suggestion)
editor.bind("<Control-Down>", lambda e: move_selection(1))
editor.bind("<Control-Up>", lambda e: move_selection(-1))
box.bind("<Double-Button-1>", lambda e: (accept_suggestion(), editor.focus_set()))

switch_model()   # load the word model at startup
window.mainloop()