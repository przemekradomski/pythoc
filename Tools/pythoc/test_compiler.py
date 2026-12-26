import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Tools.pythoc.compiler import (
    LexerError,
    LinkerError,
    ParserError,
    SemanticError,
    compile_file,
    compile_source,
    emit_c,
    _find_msvc_compiler,
    lex,
    parse,
)


class PythocCompilerTests(unittest.TestCase):
    def test_lexes_types_strings_and_numbers(self):
        tokens = lex('int value = 5\nstr text = "Ciąg znaków"\n')
        kinds = [token.kind for token in tokens]
        self.assertIn("KEYWORD", kinds)
        self.assertIn("INTEGER", kinds)
        self.assertIn("STRING", kinds)

    def test_emits_c_for_basic_program(self):
        c_source = emit_c(
            'int result = 5 + 2 * 3\n'
            'float ratio = 1.5\n'
            'str text = "Ciąg znaków"\n'
            "char letter = 'A'\n"
            "bool enabled = True\n"
        )
        self.assertIn("int64_t result = (5LL + (2LL * 3LL));", c_source)
        self.assertIn("double ratio = 1.5;", c_source)
        self.assertIn('const char * text = "Ciąg znaków";', c_source)
        self.assertIn("char letter = 'A';", c_source)
        self.assertIn("bool enabled = true;", c_source)

    def test_emits_recursive_function(self):
        source = (
            "int fibonacci(int n) {\n"
            "    if (n <= 1) {\n"
            "        return n;\n"
            "    }\n"
            "    return fibonacci(n - 1) + fibonacci(n - 2);\n"
            "}\n"
            "print(fibonacci(10))\n"
        )
        c_source = emit_c(source)
        self.assertIn("int64_t fibonacci(int64_t n);", c_source)
        self.assertIn("if ((n <= 1LL)) {", c_source)
        self.assertIn(
            "return (fibonacci((n - 1LL)) + fibonacci((n - 2LL)));",
            c_source,
        )
        self.assertIn('printf("%" PRId64 "\\n", fibonacci(10LL));', c_source)

    def test_rejects_undeclared_function(self):
        with self.assertRaisesRegex(SemanticError, "undeclared function"):
            emit_c("int result = missing(1)\n")

    def test_rejects_function_argument_type_mismatch(self):
        source = 'int identity(int value) { return value; }\nint result = identity("wrong")\n'
        with self.assertRaisesRegex(SemanticError, "expects int, got str"):
            emit_c(source)

    def test_rejects_undeclared_assignment(self):
        with self.assertRaisesRegex(SemanticError, "undeclared"):
            emit_c("missing = 1")

    def test_rejects_duplicate_declaration(self):
        with self.assertRaisesRegex(SemanticError, "already declared"):
            emit_c("int value = 1\nint value = 2")

    def test_rejects_malformed_statement(self):
        with self.assertRaises(ParserError):
            parse("int value 5")

    def test_rejects_unterminated_string(self):
        with self.assertRaises(LexerError):
            lex('str value = "unfinished')

    def test_emit_c_does_not_require_native_compiler(self):
        c_source = emit_c("int answer = 40 + 2\n")
        self.assertIn("int main(void)", c_source)

    def test_print_and_include_are_emitted(self):
        c_source = emit_c('#include "custom.h"\nint answer = 42\nprint(answer)\n')
        self.assertIn('#include "custom.h"', c_source)
        self.assertIn('printf("%" PRId64 "\\n", answer);', c_source)

    def test_utf8_bom_is_ignored(self):
        c_source = emit_c('\ufeffint answer = 42\n')
        self.assertIn("int64_t answer = 42LL;", c_source)

    def test_compile_file_accepts_pyc_source(self):
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "program.pyc"
            source_path.write_text("int answer = 42\n", encoding="utf-8")
            with patch("Tools.pythoc.compiler.link_c") as link:
                output = compile_file(source_path)
            self.assertEqual(output, source_path.with_suffix(".exe"))
            link.assert_called_once()

    def test_finds_msvc_compiler_outside_path(self):
        with tempfile.TemporaryDirectory() as directory:
            compiler_path = (
                Path(directory)
                / "VC"
                / "Tools"
                / "MSVC"
                / "14.51.36231"
                / "bin"
                / "Hostx64"
                / "x64"
                / "cl.exe"
            )
            compiler_path.parent.mkdir(parents=True)
            compiler_path.touch()
            environment = {"PATH": ""}
            with patch("Tools.pythoc.compiler.shutil.which", return_value=None):
                compiler = _find_msvc_compiler(directory, environment)
            self.assertEqual(compiler, str(compiler_path))
            self.assertIn(str(compiler_path.parent), environment["PATH"])

    def test_compile_source_reports_missing_linker(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "program.exe"
            with patch(
                "Tools.pythoc.compiler._find_linker",
                side_effect=LinkerError("no native C linker/compiler found"),
            ):
                with self.assertRaisesRegex(LinkerError, "native C linker/compiler"):
                    compile_source("int answer = 42\n", output=output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
