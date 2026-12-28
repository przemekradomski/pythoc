import subprocess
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
    emit_llvm,
    _find_llvm,
    lex,
    parse,
)


FIBONACCI_SOURCE = """\
cdef int fibonacci(int n):
    if n <= 1:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)

print(fibonacci(10))
"""


def llvm_is_installed() -> bool:
    try:
        _find_llvm()
    except LinkerError:
        return False
    return True


class PythocCompilerTests(unittest.TestCase):
    def test_lexes_cython_style_indentation_and_types(self):
        tokens = lex(FIBONACCI_SOURCE)
        kinds = [token.kind for token in tokens]
        self.assertIn("INDENT", kinds)
        self.assertIn("DEDENT", kinds)
        self.assertIn("KEYWORD", kinds)
        self.assertIn("INTEGER", kinds)

    def test_emits_llvm_for_recursive_fibonacci(self):
        llvm_ir = emit_llvm(FIBONACCI_SOURCE)
        self.assertIn("define i64 @fibonacci(i64 %arg.n)", llvm_ir)
        self.assertIn("icmp sle i64", llvm_ir)
        self.assertIn("call i64 @fibonacci", llvm_ir)
        self.assertIn("declare i32 @printf(ptr, ...)", llvm_ir)
        self.assertIn("define i32 @main()", llvm_ir)

    def test_emits_native_ir_for_all_scalar_types(self):
        source = """\
cdef int count = 5
cdef float ratio = 1.25
cdef bool enabled = True
cdef str label = "ready"
cdef char letter = 'A'
print(count)
print(ratio)
print(enabled)
print(label)
print(letter)
"""
        llvm_ir = emit_llvm(source)
        self.assertIn("store i64 5", llvm_ir)
        self.assertIn("store double 1.25000000000000000e+00", llvm_ir)
        self.assertIn("@.true", llvm_ir)
        self.assertIn("@.str.0", llvm_ir)
        self.assertIn("@.fmt.char", llvm_ir)

    def test_rejects_undeclared_variable(self):
        with self.assertRaisesRegex(SemanticError, "undeclared variable"):
            emit_llvm("print(missing)\n")

    def test_rejects_undeclared_function(self):
        with self.assertRaisesRegex(SemanticError, "undeclared function"):
            emit_llvm("cdef int answer = missing(1)\n")

    def test_rejects_function_argument_type_mismatch(self):
        source = """\
cdef int identity(int value):
    return value
cdef int result = identity("wrong")
"""
        with self.assertRaisesRegex(SemanticError, "expects int, got str"):
            emit_llvm(source)

    def test_rejects_non_boolean_if_condition(self):
        source = """\
cdef int value = 5
if value:
    print(value)
"""
        with self.assertRaisesRegex(SemanticError, "condition must have type bool"):
            emit_llvm(source)

    def test_rejects_incomplete_function_return(self):
        source = """\
cdef int identity(int value):
    if value > 0:
        return value
"""
        with self.assertRaisesRegex(SemanticError, "may finish without returning"):
            emit_llvm(source)

    def test_rejects_c_style_braces(self):
        with self.assertRaises(ParserError):
            parse("cdef int fib(int n) { return n }\n")

    def test_rejects_unterminated_string(self):
        with self.assertRaises(LexerError):
            lex('print("unfinished\n')

    def test_compile_file_uses_cpy_extension_for_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "program.cpy"
            source_path.write_text(FIBONACCI_SOURCE, encoding="utf-8")
            with patch("Tools.pythoc.compiler.compile_source") as compile_mock:
                compile_mock.return_value = source_path.with_suffix(".exe")
                output = compile_file(source_path)
            self.assertEqual(output, source_path.with_suffix(".exe"))
            compile_mock.assert_called_once_with(
                FIBONACCI_SOURCE,
                output=source_path.with_suffix(".exe"),
                emit_llvm_path=None,
            )

    def test_compile_source_reports_missing_llvm(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "program.exe"
            with patch(
                "Tools.pythoc.compiler._find_llvm",
                side_effect=LinkerError("LLVM Clang is required"),
            ):
                with self.assertRaisesRegex(LinkerError, "LLVM Clang is required"):
                    compile_source(FIBONACCI_SOURCE, output=output)
            self.assertFalse(output.exists())

    @unittest.skipUnless(llvm_is_installed(), "LLVM Clang is not installed")
    def test_compiles_and_runs_fibonacci_executable(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "fibonacci.exe"
            compile_source(FIBONACCI_SOURCE, output=output)
            result = subprocess.run([str(output)], capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout.strip(), "55")

    @unittest.skipUnless(llvm_is_installed(), "LLVM Clang is not installed")
    def test_compiles_scalar_types_and_if_else(self):
        source = """\
cdef float ratio = 1.5
cdef bool enabled = True
cdef str label = "ready"
cdef char mark = 'A'
if enabled:
    print(ratio)
else:
    print(0.0)
print(label)
print(mark)
"""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "scalars.exe"
            compile_source(source, output=output)
            result = subprocess.run([str(output)], capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout.splitlines(), ["1.500000", "ready", "A"])


if __name__ == "__main__":
    unittest.main()
