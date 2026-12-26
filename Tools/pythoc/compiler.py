import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


class PythocError(Exception):
    pass


class LexerError(PythocError):
    pass


class ParserError(PythocError):
    pass


class SemanticError(PythocError):
    pass


class LinkerError(PythocError):
    pass


KEYWORDS = {"int", "float", "str", "char", "bool", "print", "true", "false", "True", "False"}
SINGLE_CHAR_TOKENS = {"(", ")", "{", "}", "[", "]", ";", ",", "+", "-", "*", "/", "%", "=", "<", ">", "!"}


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    line: int
    column: int


class Lexer:
    def __init__(self, source: str):
        self.source = source
        self.index = 0
        self.line = 1
        self.column = 1

    def _advance(self) -> str:
        char = self.source[self.index]
        self.index += 1
        if char == "\n":
            self.line += 1
            self.column = 1
        else:
            self.column += 1
        return char

    def lex(self) -> list[Token]:
        tokens: list[Token] = []
        while self.index < len(self.source):
            char = self.source[self.index]
            if char == "\ufeff" and self.index == 0:
                self._advance()
                continue
            if char.isspace():
                if char == "\n":
                    tokens.append(Token("NEWLINE", char, self.line, self.column))
                self._advance()
                continue
            if char == "#" and self.column == 1:
                start = self.index
                line = self.line
                column = self.column
                while self.index < len(self.source) and self.source[self.index] != "\n":
                    self._advance()
                tokens.append(Token("PREPROCESSOR", self.source[start:self.index].strip(), line, column))
                continue
            if char.isalpha() or char == "_":
                line, column = self.line, self.column
                start = self.index
                while self.index < len(self.source):
                    current = self.source[self.index]
                    if not (current.isalnum() or current == "_"):
                        break
                    self._advance()
                text = self.source[start:self.index]
                kind = "KEYWORD" if text in KEYWORDS else "IDENTIFIER"
                tokens.append(Token(kind, text, line, column))
                continue
            if char.isdigit():
                line, column = self.line, self.column
                start = self.index
                dots = 0
                while self.index < len(self.source):
                    current = self.source[self.index]
                    if current.isdigit():
                        self._advance()
                    elif current == "." and dots == 0:
                        dots += 1
                        self._advance()
                    else:
                        break
                text = self.source[start:self.index]
                tokens.append(Token("FLOAT" if dots else "INTEGER", text, line, column))
                continue
            if char in ('"', "'"):
                quote = char
                line, column = self.line, self.column
                self._advance()
                value: list[str] = []
                while self.index < len(self.source):
                    current = self._advance()
                    if current == quote:
                        break
                    if current == "\\":
                        if self.index >= len(self.source):
                            raise LexerError(f"unterminated escape at line {line}, column {column}")
                        escape = self._advance()
                        value.append({"n": "\n", "r": "\r", "t": "\t", '"': '"', "'": "'", "\\": "\\"}.get(escape, escape))
                    else:
                        value.append(current)
                else:
                    raise LexerError(f"unterminated string at line {line}, column {column}")
                kind = "CHAR" if quote == "'" else "STRING"
                tokens.append(Token(kind, "".join(value), line, column))
                continue
            if char in SINGLE_CHAR_TOKENS:
                tokens.append(Token("SYMBOL", char, self.line, self.column))
                self._advance()
                continue
            raise LexerError(f"unexpected character {char!r} at line {self.line}, column {self.column}")
        tokens.append(Token("EOF", "", self.line, self.column))
        return tokens


# ASAT: Abstract Syntax Analysis Tree
@dataclass
class Include:
    path: str


@dataclass
class IntegerExpr:
    value: int
    result_type: str = "int"


@dataclass
class FloatExpr:
    value: float
    result_type: str = "float"


@dataclass
class StringExpr:
    value: str
    result_type: str = "str"


@dataclass
class CharExpr:
    value: str
    result_type: str = "char"


@dataclass
class BoolExpr:
    value: bool
    result_type: str = "bool"


@dataclass
class NameExpr:
    name: str
    result_type: Optional[str] = None


@dataclass
class BinaryExpr:
    operator: str
    left: object
    right: object
    result_type: Optional[str] = None


@dataclass
class VarDecl:
    type_name: str
    name: str
    value: object


@dataclass
class Assignment:
    name: str
    value: object


@dataclass
class PrintStmt:
    value: object


@dataclass
class Program:
    nodes: list[object]


class Parser:
    def __init__(self, tokens: Iterable[Token]):
        self.tokens = list(tokens)
        self.index = 0

    def current(self) -> Token:
        return self.tokens[self.index]

    def _peek(self, offset: int = 1) -> Token:
        position = min(self.index + offset, len(self.tokens) - 1)
        return self.tokens[position]

    def _match_symbol(self, text: str) -> bool:
        if self.current().kind == "SYMBOL" and self.current().text == text:
            self.index += 1
            return True
        return False

    def _skip_separators(self) -> None:
        while self.current().kind == "NEWLINE" or (
            self.current().kind == "SYMBOL" and self.current().text == ";"
        ):
            self.index += 1

    def parse(self) -> Program:
        nodes: list[object] = []
        self._skip_separators()
        while self.current().kind != "EOF":
            if self.current().kind == "PREPROCESSOR":
                directive = self.current().text
                self.index += 1
                if directive.startswith("#include"):
                    quote_start = directive.find('"')
                    quote_end = directive.find('"', quote_start + 1) if quote_start != -1 else -1
                    angle_start = directive.find('<')
                    angle_end = directive.find('>', angle_start + 1) if angle_start != -1 else -1
                    if quote_start != -1 and quote_end != -1:
                        include_path = directive[quote_start + 1:quote_end]
                        include_syntax = f'"{escape_c_string(include_path)}"'
                    elif angle_start != -1 and angle_end != -1:
                        include_path = directive[angle_start + 1:angle_end]
                        include_syntax = f"<{include_path}>"
                    else:
                        raise ParserError(f"invalid include directive: {directive}")
                    nodes.append(Include(include_syntax))
                else:
                    raise ParserError(f"unsupported preprocessor directive: {directive}")
            elif self.current().kind == "KEYWORD" and self.current().text in {"int", "float", "str", "char", "bool"}:
                nodes.append(self._parse_declaration())
            elif self.current().kind == "KEYWORD" and self.current().text == "print":
                nodes.append(self._parse_print())
            elif self.current().kind == "IDENTIFIER":
                nodes.append(self._parse_assignment())
            else:
                token = self.current()
                raise ParserError(f"unexpected {token.text!r} at line {token.line}, column {token.column}")
            self._skip_separators()
        return Program(nodes)

    def _parse_declaration(self) -> VarDecl:
        type_name = self.current().text
        self.index += 1
        name = self._expect_identifier()
        self._expect_symbol("=")
        value = self._parse_expression()
        self._end_statement()
        return VarDecl(type_name, name, value)

    def _parse_assignment(self) -> Assignment:
        name = self._expect_identifier()
        self._expect_symbol("=")
        value = self._parse_expression()
        self._end_statement()
        return Assignment(name, value)

    def _parse_print(self) -> PrintStmt:
        self.index += 1
        self._expect_symbol("(")
        value = self._parse_expression()
        self._expect_symbol(")")
        self._end_statement()
        return PrintStmt(value)

    def _parse_expression(self) -> object:
        return self._parse_additive()

    def _parse_additive(self) -> object:
        left = self._parse_multiplicative()
        while self.current().kind == "SYMBOL" and self.current().text in {"+", "-"}:
            operator = self.current().text
            self.index += 1
            left = BinaryExpr(operator, left, self._parse_multiplicative())
        return left

    def _parse_multiplicative(self) -> object:
        left = self._parse_primary()
        while self.current().kind == "SYMBOL" and self.current().text in {"*", "/", "%"}:
            operator = self.current().text
            self.index += 1
            left = BinaryExpr(operator, left, self._parse_primary())
        return left

    def _parse_primary(self) -> object:
        token = self.current()
        if token.kind == "INTEGER":
            self.index += 1
            return IntegerExpr(int(token.text))
        if token.kind == "FLOAT":
            self.index += 1
            return FloatExpr(float(token.text))
        if token.kind == "STRING":
            self.index += 1
            return StringExpr(token.text)
        if token.kind == "CHAR":
            self.index += 1
            if len(token.text) != 1:
                raise ParserError(f"char literal must contain one character at line {token.line}")
            return CharExpr(token.text)
        if token.kind == "KEYWORD" and token.text in {"true", "True"}:
            self.index += 1
            return BoolExpr(True)
        if token.kind == "KEYWORD" and token.text in {"false", "False"}:
            self.index += 1
            return BoolExpr(False)
        if token.kind == "IDENTIFIER":
            self.index += 1
            return NameExpr(token.text)
        if self._match_symbol("("):
            expression = self._parse_expression()
            self._expect_symbol(")")
            return expression
        raise ParserError(f"expected expression at line {token.line}, column {token.column}")

    def _expect_identifier(self) -> str:
        token = self.current()
        if token.kind != "IDENTIFIER":
            raise ParserError(f"expected identifier at line {token.line}, column {token.column}")
        self.index += 1
        return token.text

    def _expect_symbol(self, text: str) -> None:
        token = self.current()
        if token.kind != "SYMBOL" or token.text != text:
            raise ParserError(f"expected {text!r} at line {token.line}, column {token.column}")
        self.index += 1

    def _end_statement(self) -> None:
        if self.current().kind in {"NEWLINE", "EOF"}:
            return
        if self._match_symbol(";"):
            return
        token = self.current()
        raise ParserError(f"expected end of statement at line {token.line}, column {token.column}")


class SemanticAnalyzer:
    def __init__(self):
        self.symbols: dict[str, str] = {}

    def analyze(self, program: Program) -> Program:
        for node in program.nodes:
            if isinstance(node, VarDecl):
                if node.name in self.symbols:
                    raise SemanticError(f"variable {node.name!r} is already declared")
                expression_type = self._expression_type(node.value)
                if not self._types_compatible(node.type_name, expression_type):
                    raise SemanticError(
                        f"cannot initialize {node.type_name} {node.name} with {expression_type}"
                    )
                self.symbols[node.name] = node.type_name
            elif isinstance(node, Assignment):
                if node.name not in self.symbols:
                    raise SemanticError(f"use of undeclared variable {node.name!r}")
                expression_type = self._expression_type(node.value)
                if not self._types_compatible(self.symbols[node.name], expression_type):
                    raise SemanticError(
                        f"cannot assign {expression_type} to {self.symbols[node.name]} {node.name}"
                    )
            elif isinstance(node, PrintStmt):
                self._expression_type(node.value)
        return program

    def _expression_type(self, expression: object) -> str:
        if hasattr(expression, "result_type"):
            if isinstance(expression, NameExpr):
                if expression.name not in self.symbols:
                    raise SemanticError(f"use of undeclared variable {expression.name!r}")
                expression.result_type = self.symbols[expression.name]
            elif isinstance(expression, BinaryExpr):
                left = self._expression_type(expression.left)
                right = self._expression_type(expression.right)
                if left not in {"int", "float"} or right not in {"int", "float"}:
                    raise SemanticError("arithmetic operators require numeric operands")
                expression.result_type = "float" if "float" in {left, right} else "int"
            return expression.result_type
        raise SemanticError("unsupported expression in ASAT")

    @staticmethod
    def _types_compatible(declared: str, expression: str) -> bool:
        if declared == expression:
            return True
        return declared == "float" and expression == "int"


def escape_c_string(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


class CBackend:
    def generate(self, program: Program) -> str:
        lines = [
            '#include <inttypes.h>',
            '#include <stdint.h>',
            '#include <stdio.h>',
            '#include <stdbool.h>',
        ]
        for node in program.nodes:
            if isinstance(node, Include):
                lines.append(f"#include {node.path}")
        lines.append("")
        lines.append("int main(void)")
        lines.append("{")
        for node in program.nodes:
            if isinstance(node, VarDecl):
                lines.append("    " + self._declaration(node) + ";")
            elif isinstance(node, Assignment):
                lines.append(f"    {node.name} = {self._expression(node.value)};")
            elif isinstance(node, PrintStmt):
                lines.append("    " + self._print(node.value))
        lines.append("    return 0;")
        lines.append("}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _c_type(type_name: str) -> str:
        return {
            "int": "int64_t",
            "float": "double",
            "str": "const char *",
            "char": "char",
            "bool": "bool",
        }[type_name]

    def _declaration(self, node: VarDecl) -> str:
        c_type = self._c_type(node.type_name)
        return f"{c_type} {node.name} = {self._expression(node.value)}"

    def _expression(self, expression: object) -> str:
        if isinstance(expression, IntegerExpr):
            return f"{expression.value}LL"
        if isinstance(expression, FloatExpr):
            return repr(expression.value)
        if isinstance(expression, StringExpr):
            return f'"{escape_c_string(expression.value)}"'
        if isinstance(expression, CharExpr):
            return f"'{escape_c_string(expression.value)}'"
        if isinstance(expression, BoolExpr):
            return "true" if expression.value else "false"
        if isinstance(expression, NameExpr):
            return expression.name
        if isinstance(expression, BinaryExpr):
            left = self._expression(expression.left)
            right = self._expression(expression.right)
            return f"({left} {expression.operator} {right})"
        raise PythocError("unsupported ASAT expression")

    def _print(self, expression: object) -> str:
        expression_type = getattr(expression, "result_type", None)
        format_string = {
            "int": '"%" PRId64 "\\n"',
            "float": '"%f\\n"',
            "str": '"%s\\n"',
            "char": '"%c\\n"',
            "bool": '"%s\\n"',
        }.get(expression_type, '"%s\\n"')
        value = self._expression(expression)
        if expression_type == "bool":
            return f'printf({format_string}, {value} ? "true" : "false");'
        if expression_type == "int":
            return f'printf("%" PRId64 "\\n", {value});'
        return f"printf({format_string}, {value});"


def lex(source: str) -> list[Token]:
    return Lexer(source).lex()


def parse(source: str) -> Program:
    return Parser(lex(source)).parse()


def analyze(program: Program) -> Program:
    return SemanticAnalyzer().analyze(program)


def emit_c(source: str) -> str:
    return CBackend().generate(analyze(parse(source)))


def _find_visual_studio() -> Optional[tuple[str, dict[str, str]]]:
    if sys.platform != "win32":
        return None

    program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = Path(program_files_x86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None

    query = subprocess.run(
        [
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        text=True,
        capture_output=True,
    )
    if query.returncode != 0:
        details = query.stderr.strip() or query.stdout.strip() or f"exit code {query.returncode}"
        raise LinkerError(f"could not locate Visual Studio C++ tools:\n{details}")
    installation_path = query.stdout.strip()
    if not installation_path:
        return None

    vsdevcmd = Path(installation_path) / "Common7" / "Tools" / "VsDevCmd.bat"
    if not vsdevcmd.is_file():
        raise LinkerError(f"Visual Studio developer command script not found: {vsdevcmd}")

    with tempfile.TemporaryDirectory(prefix="pythoc-vs-") as directory:
        activation_script = Path(directory) / "activate.bat"
        activation_script.write_text(
            f'@echo off\r\ncall "{vsdevcmd}" -arch=x64 >nul\r\n'
            "if errorlevel 1 exit /b %errorlevel%\r\nset\r\n",
            encoding="utf-8",
        )
        activation = subprocess.run(
            [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", str(activation_script)],
            text=True,
            capture_output=True,
        )
    if activation.returncode != 0:
        details = activation.stderr.strip() or activation.stdout.strip() or f"exit code {activation.returncode}"
        raise LinkerError(f"could not initialize the Visual Studio C++ environment:\n{details}")

    environment = os.environ.copy()
    for line in activation.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key:
            environment[key] = value

    compiler = shutil.which("cl", path=environment.get("PATH"))
    if compiler is None:
        raise LinkerError("Visual Studio C++ tools were found, but cl.exe is not available")
    return compiler, environment


def _find_linker() -> tuple[str, list[str], Optional[dict[str, str]]]:
    candidates = (
        ("clang-cl", ["/nologo"]),
        ("cl", ["/nologo"]),
        ("clang", []),
        ("gcc", []),
    )
    for executable, common_args in candidates:
        path = shutil.which(executable)
        if path:
            return path, common_args, None
    visual_studio = _find_visual_studio()
    if visual_studio is not None:
        compiler, environment = visual_studio
        return compiler, ["/nologo"], environment
    raise LinkerError(
        "no native C linker/compiler found (install LLVM clang or MSVC Build Tools)"
    )


def link_c(c_source: Path, output: Path) -> None:
    compiler, common_args, environment = _find_linker()
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    compiler_name = Path(compiler).name.lower()
    if compiler_name in {"clang-cl", "clang-cl.exe"}:
        arguments = [
            compiler,
            *common_args,
            "/utf-8",
            f"/Fo{c_source.with_suffix('.obj')}",
            f"/Fe{output}",
            str(c_source),
        ]
    elif Path(compiler).name.lower() == "cl.exe":
        arguments = [
            compiler,
            *common_args,
            "/utf-8",
            f"/Fo{c_source.with_suffix('.obj')}",
            f"/Fe{output}",
            str(c_source),
        ]
    else:
        arguments = [compiler, *common_args, str(c_source), "-o", str(output)]
    result = subprocess.run(
        arguments,
        text=True,
        capture_output=True,
        cwd=c_source.parent,
        env=environment,
    )
    if result.returncode != 0:
        details = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
        raise LinkerError(f"link failed:\n{details}")
    if not output.exists():
        raise LinkerError(f"linker did not create output file: {output}")


def compile_source(source: str, output: Optional[Path] = None, emit_c_path: Optional[Path] = None) -> Path:
    c_source = emit_c(source)
    if emit_c_path is not None:
        emit_c_path.write_text(c_source, encoding="utf-8")
    if output is None:
        output = Path("program.exe")
    with tempfile.TemporaryDirectory(prefix="pythoc-") as directory:
        c_path = Path(directory) / "program.c"
        c_path.write_text(c_source, encoding="utf-8")
        link_c(c_path, output)
    return output


def compile_file(source_path: Path, output: Optional[Path] = None, emit_c_path: Optional[Path] = None) -> Path:
    source_path = Path(source_path)
    source = source_path.read_text(encoding="utf-8")
    if output is None:
        output = source_path.with_suffix(".exe")
    return compile_source(source, output=output, emit_c_path=emit_c_path)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compile Pythoc source to a native Windows executable")
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--emit-c", type=Path, help="write generated C source and do not link")
    args = parser.parse_args(argv)

    try:
        source = args.source.read_text(encoding="utf-8")
        c_source = emit_c(source)
        if args.emit_c:
            args.emit_c.write_text(c_source, encoding="utf-8")
            print(args.emit_c)
            return 0
        output = args.output or args.source.with_suffix(".exe")
        with tempfile.TemporaryDirectory(prefix="pythoc-") as directory:
            c_path = Path(directory) / "program.c"
            c_path.write_text(c_source, encoding="utf-8")
            link_c(c_path, output)
        print(output)
        return 0
    except (OSError, PythocError) as error:
        print(f"pythoc: error: {error}", file=sys.stderr)
        return 1
