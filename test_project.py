import unittest
from preprocess import code_to_words, replace_rare, code_to_words_with_offsets
from ngram import NGramModel
from syntax_check import is_valid, missing_brackets, statement_starts


class TestPreprocess(unittest.TestCase):

    def test_splits_code_into_words(self):
        words = code_to_words("x = foo(1)\n")
        self.assertEqual(words, ["x", "=", "foo", "(", "1", ")", "<NEWLINE>"])

    def test_strings_become_placeholder(self):
        words = code_to_words('name = "hello"\n')
        self.assertEqual(words, ["name", "=", "<STR>", "<NEWLINE>"])

    def test_comments_are_skipped(self):
        words = code_to_words("x = 1  # a comment\n")
        self.assertNotIn("# a comment", words)

    def test_unfinished_code_does_not_crash(self):
        words = code_to_words("print(x")
        self.assertEqual(words[:3], ["print", "(", "x"])

    def test_rare_words_become_unk(self):
        result = replace_rare([["a", "a", "b"]], min_count=2)
        self.assertEqual(result, [["a", "a", "<UNK>"]])

    def test_offsets_point_to_the_word(self):
        code = "x = 1\ny = 2\n"
        for word, offset in code_to_words_with_offsets(code):
            if word != "<NEWLINE>":
                self.assertEqual(code[offset:offset + len(word)], word)


class TestNGram(unittest.TestCase):

    def setUp(self):
        self.model = NGramModel(max_n=3)
        self.model.train([
            ["import", "os"],
            ["import", "os"],
            ["import", "sys"],
            ["for", "i", "in", "range"],
        ])

    def test_most_common_word_comes_first(self):
        self.assertEqual(self.model.predict(["import"], n=2)[0], "os")

    def test_returns_at_most_k_suggestions(self):
        self.assertLessEqual(len(self.model.predict(["import"], n=2, k=1)), 1)

    def test_uses_longer_context(self):
        self.assertEqual(self.model.predict(["i", "in"], n=3)[0], "range")

    def test_backoff_for_unseen_context(self):
        # "while" was never seen, so it should back off and still suggest something
        self.assertGreater(len(self.model.predict(["while"], n=3)), 0)

    def test_never_suggests_unk(self):
        model = NGramModel(max_n=2)
        model.train([["x", "<UNK>"], ["x", "<UNK>"], ["x", "y"]])
        self.assertNotIn("<UNK>", model.predict(["x"], n=2))

    def test_laplace_unseen_word_not_zero(self):
        self.assertGreater(self.model.probability(["import"], "json", n=2), 0)

    def test_laplace_seen_word_more_likely(self):
        p_os = self.model.probability(["import"], "os", n=2)
        p_sys = self.model.probability(["import"], "sys", n=2)
        self.assertGreater(p_os, p_sys)


class TestSyntaxCheck(unittest.TestCase):

    def test_closes_open_brackets(self):
        self.assertEqual(missing_brackets("foo([1, 2"), "])")

    def test_finds_statement_starts(self):
        self.assertEqual(statement_starts("x = 1\ny = 2\n"), [0, 6])

    def test_valid_suggestions_accepted(self):
        self.assertTrue(is_valid("for i in ", "range"))
        self.assertTrue(is_valid("def __init__(self", ","))
        self.assertTrue(is_valid("def __init__(self", ")"))
        self.assertTrue(is_valid("import ", "os"))
        self.assertTrue(is_valid("", "else"))

    def test_invalid_suggestions_rejected(self):
        self.assertFalse(is_valid("for i in ", ")"))
        self.assertFalse(is_valid("import ", "("))
        self.assertFalse(is_valid("x = ", "def"))


if __name__ == "__main__":
    unittest.main()