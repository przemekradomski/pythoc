import argparse
import ast
import io
import os
import shutil
import subprocess
import sys
import tempfile
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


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


TYPES = {"int", "float", "bool", "str", "char"}
KEYWORDS = TYPES | {"cdef", "if", "else", "return", "print", "True", "False"}


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    line: int
    column: int


class Lexer:
    def __init__(self, source: str):
        self.source = source

    def lex(self) -> list[Token]:
        tokens: list[Token] = []
        try:
            stream = tokenize.generate_tokens(io.StringIO(self.source).readline)
            for token in stream:
                kind = token.type
                text = token.string
                line, column = token.start
                if kind in {tokenize.ENCODING, tokenize.NL, tokenize.COMMENT}:
                    continue
                if kind == tokenize.NAME:
                    kind = "KEYWORD" if text in KEYWORDS else "IDENTIFIER"
                elif kind == tokenize.NUMBER:
                    kind = "FLOAT" if any(marker in text.lower() for marker in (".", "e")) else "INTEGER"
                elif kind == tokenize.STRING:
                    kind = "CHAR" if text.startswith("'") else "STRING"
                    try:
                        text = ast.literal_eval(text)
                    except (SyntaxError, ValueError) as error:
                        raise LexerError(f"invalid string at line {line}, column {column + 1}") from error
                elif kind == tokenize.OP:
                    kind = "SYMBOL"
                elif kind == tokenize.NEWLINE:
                    kind = "NEWLINE"
                elif kind == tokenize.INDENT:
                    kind = "INDENT"
                elif kind == tokenize.DEDENT:
                    kind = "DEDENT"
                elif kind == tokenize.ENDMARKER:
                    kind = "EOF"
                    text = ""
                else:
                    raise LexerError(f"unsupported token {text!r} at line {line}, column {column + 1}")
                tokens.append(Token(kind, text, line, column + 1))
        except (tokenize.TokenError, IndentationError) as error:
            details = error.args[0] if error.args else str(error)
            raise LexerError(str(details)) from error
        if not tokens or tokens[-1].kind != "EOF":
            tokens.append(Token("EOF", "", 1, 1))
        return tokens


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
class UnaryExpr:
    operator: str
    operand: object
    result_type: Optional[str] = None


@dataclass
class BinaryExpr:
    operator: str
    left: object
    right: object
    result_type: Optional[str] = None


@dataclass
class CallExpr:
    name: str
    arguments: list[object]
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
class ReturnStmt:
    value: object


@dataclass
class IfStmt:
    condition: object
    body: list[object]
    else_body: list[object]


@dataclass
class FunctionDecl:
    return_type: str
    name: str
    parameters: list[tuple[str, str]]
    body: list[object]


@dataclass
class Program:
    nodes: list[object]


class Parser:
    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.index = 0

    def current(self) -> Token:
        return self.tokens[self.index]

    def _peek(self, offset: int = 1) -> Token:
        return self.tokens[min(self.index + offset, len(self.tokens) - 1)]

    def _match(self, kind: str, text: Optional[str] = None) -> bool:
        token = self.current()
        if token.kind == kind and (text is None or token.text == text):
            self.index += 1
            return True
        return False

    def _expect(self, kind: str, text: Optional[str] = None) -> Token:
        token = self.current()
        if token.kind != kind or (text is not None and token.text != text):
            expected = repr(text) if text is not None else kind.lower()
            raise ParserError(
                f"expected {expected} at line {token.line}, column {token.column}"
            )
        self.index += 1
        return token

    def _skip_newlines(self) -> None:
        while self._match("NEWLINE"):
            pass

    def parse(self) -> Program:
        nodes: list[object] = []
        self._skip_newlines()
        while self.current().kind != "EOF":
            statement = self._parse_statement()
            nodes.append(statement)
            if not isinstance(statement, (FunctionDecl, IfStmt)):
                self._expect("NEWLINE")
            self._skip_newlines()
        return Program(nodes)

    def _parse_statement(self) -> object:
        token = self.current()
        if token.kind == "KEYWORD" and token.text == "cdef":
            self.index += 1
            type_name = self._expect_type()
            name = self._expect("IDENTIFIER").text
            if self._match("SYMBOL", "("):
                return self._parse_function(type_name, name)
            self._expect("SYMBOL", "=")
            value = self._parse_expression()
            return VarDecl(type_name, name, value)
        if token.kind == "KEYWORD" and token.text == "if":
            self.index += 1
            condition = self._parse_expression()
            self._expect("SYMBOL", ":")
            body = self._parse_block()
            else_body: list[object] = []
            if self.current().kind == "KEYWORD" and self.current().text == "else":
                self.index += 1
                self._expect("SYMBOL", ":")
                else_body = self._parse_block()
            return IfStmt(condition, body, else_body)
        if token.kind == "KEYWORD" and token.text == "return":
            self.index += 1
            return ReturnStmt(self._parse_expression())
        if token.kind == "KEYWORD" and token.text == "print":
            self.index += 1
            self._expect("SYMBOL", "(")
            value = self._parse_expression()
            self._expect("SYMBOL", ")")
            return PrintStmt(value)
        if token.kind == "IDENTIFIER":
            name = self._expect("IDENTIFIER").text
            self._expect("SYMBOL", "=")
            return Assignment(name, self._parse_expression())
        raise ParserError(f"unexpected {token.text!r} at line {token.line}, column {token.column}")

    def _parse_function(self, return_type: str, name: str) -> FunctionDecl:
        parameters: list[tuple[str, str]] = []
        if not self._match("SYMBOL", ")"):
            while True:
                parameter_type = self._expect_type()
                parameter_name = self._expect("IDENTIFIER").text
                parameters.append((parameter_type, parameter_name))
                if self._match("SYMBOL", ")"):
                    break
                self._expect("SYMBOL", ",")
        self._expect("SYMBOL", ":")
        return FunctionDecl(return_type, name, parameters, self._parse_block())

    def _parse_block(self) -> list[object]:
        self._expect("NEWLINE")
        self._expect("INDENT")
        statements: list[object] = []
        self._skip_newlines()
        while self.current().kind != "DEDENT":
            if self.current().kind == "EOF":
                token = self.current()
                raise ParserError(f"expected indented block to end at line {token.line}")
            statement = self._parse_statement()
            statements.append(statement)
            if not isinstance(statement, (FunctionDecl, IfStmt)):
                self._expect("NEWLINE")
            self._skip_newlines()
        self._expect("DEDENT")
        return statements

    def _expect_type(self) -> str:
        token = self.current()
        if token.kind != "KEYWORD" or token.text not in TYPES:
            raise ParserError(f"expected type name at line {token.line}, column {token.column}")
        self.index += 1
        return token.text

    def _parse_expression(self) -> object:
        left = self._parse_additive()
        if self.current().kind == "SYMBOL" and self.current().text in {
            "<", "<=", ">", ">=", "==", "!=",
        }:
            operator = self.current().text
            self.index += 1
            return BinaryExpr(operator, left, self._parse_additive())
        return left

    def _parse_additive(self) -> object:
        left = self._parse_multiplicative()
        while self.current().kind == "SYMBOL" and self.current().text in {"+", "-"}:
            operator = self.current().text
            self.index += 1
            left = BinaryExpr(operator, left, self._parse_multiplicative())
        return left

    def _parse_multiplicative(self) -> object:
        left = self._parse_unary()
        while self.current().kind == "SYMBOL" and self.current().text in {"*", "/", "%"}:
            operator = self.current().text
            self.index += 1
            left = BinaryExpr(operator, left, self._parse_unary())
        return left

    def _parse_unary(self) -> object:
        if self.current().kind == "SYMBOL" and self.current().text in {"+", "-"}:
            operator = self.current().text
            self.index += 1
            return UnaryExpr(operator, self._parse_unary())
        return self._parse_primary()

    def _parse_primary(self) -> object:
        token = self.current()
        if token.kind == "INTEGER":
            self.index += 1
            return IntegerExpr(int(token.text.replace("_", "")))
        if token.kind == "FLOAT":
            self.index += 1
            return FloatExpr(float(token.text.replace("_", "")))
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
            name = token.text
            self.index += 1
            if self._match("SYMBOL", "("):
                arguments: list[object] = []
                if not self._match("SYMBOL", ")"):
                    while True:
                        arguments.append(self._parse_expression())
                        if self._match("SYMBOL", ")"):
                            break
                        self._expect("SYMBOL", ",")
                return CallExpr(name, arguments)
            return NameExpr(name)
        if self._match("SYMBOL", "("):
            expression = self._parse_expression()
            self._expect("SYMBOL", ")")
            return expression
        raise ParserError(f"expected expression at line {token.line}, column {token.column}")


class SemanticAnalyzer:
    def __init__(self):
        self.functions: dict[str, tuple[str, list[str]]] = {}
        self.globals: dict[str, str] = {}

    def analyze(self, program: Program) -> Program:
        for node in program.nodes:
            if isinstance(node, FunctionDecl):
                if node.name in self.functions:
                    raise SemanticError(f"function {node.name!r} is already declared")
                self.functions[node.name] = (
                    node.return_type,
                    [type_name for type_name, _ in node.parameters],
                )
        for node in program.nodes:
            if isinstance(node, FunctionDecl):
                self._analyze_function(node)
            else:
                self._analyze_statement(node, self.globals, None)
        return program

    def _analyze_function(self, function: FunctionDecl) -> None:
        scope: dict[str, str] = {}
        for type_name, name in function.parameters:
            if name in scope:
                raise SemanticError(f"parameter {name!r} is already declared")
            scope[name] = type_name
        self._analyze_block(function.body, scope, function.return_type)
        if not self._block_returns(function.body):
            raise SemanticError(f"function {function.name!r} may finish without returning a value")

    def _block_returns(self, statements: list[object]) -> bool:
        for statement in statements:
            if isinstance(statement, ReturnStmt):
                return True
            if isinstance(statement, IfStmt) and statement.else_body:
                if self._block_returns(statement.body) and self._block_returns(statement.else_body):
                    return True
        return False

    def _analyze_block(
        self,
        statements: list[object],
        parent_scope: dict[str, str],
        return_type: Optional[str],
    ) -> None:
        scope = parent_scope.copy()
        for statement in statements:
            self._analyze_statement(statement, scope, return_type)

    def _analyze_statement(
        self,
        node: object,
        scope: dict[str, str],
        return_type: Optional[str],
    ) -> None:
        if isinstance(node, VarDecl):
            if node.name in scope or node.name in self.functions:
                raise SemanticError(f"variable {node.name!r} is already declared")
            value_type = self._expression_type(node.value, scope)
            if not self._compatible(node.type_name, value_type):
                raise SemanticError(f"cannot initialize {node.type_name} {node.name} with {value_type}")
            scope[node.name] = node.type_name
        elif isinstance(node, Assignment):
            if node.name not in scope:
                raise SemanticError(f"use of undeclared variable {node.name!r}")
            value_type = self._expression_type(node.value, scope)
            if not self._compatible(scope[node.name], value_type):
                raise SemanticError(f"cannot assign {value_type} to {scope[node.name]} {node.name}")
        elif isinstance(node, PrintStmt):
            self._expression_type(node.value, scope)
        elif isinstance(node, ReturnStmt):
            if return_type is None:
                raise SemanticError("return statement outside a function")
            value_type = self._expression_type(node.value, scope)
            if not self._compatible(return_type, value_type):
                raise SemanticError(f"cannot return {value_type} from {return_type} function")
        elif isinstance(node, IfStmt):
            condition_type = self._expression_type(node.condition, scope)
            if condition_type != "bool":
                raise SemanticError("if condition must have type bool")
            self._analyze_block(node.body, scope, return_type)
            self._analyze_block(node.else_body, scope, return_type)

    def _expression_type(self, expression: object, scope: dict[str, str]) -> str:
        if isinstance(expression, (IntegerExpr, FloatExpr, StringExpr, CharExpr, BoolExpr)):
            return expression.result_type
        if isinstance(expression, NameExpr):
            if expression.name not in scope:
                raise SemanticError(f"use of undeclared variable {expression.name!r}")
            expression.result_type = scope[expression.name]
            return expression.result_type
        if isinstance(expression, UnaryExpr):
            operand_type = self._expression_type(expression.operand, scope)
            if operand_type not in {"int", "float"}:
                raise SemanticError("unary numeric operators require int or float operands")
            expression.result_type = operand_type
            return operand_type
        if isinstance(expression, BinaryExpr):
            left_type = self._expression_type(expression.left, scope)
            right_type = self._expression_type(expression.right, scope)
            if expression.operator in {"<", "<=", ">", ">=", "==", "!="}:
                if left_type != right_type and {left_type, right_type} != {"int", "float"}:
                    raise SemanticError("comparison operands must have compatible types")
                if left_type not in {"int", "float", "bool", "char"}:
                    raise SemanticError("comparison operators do not support str operands")
                expression.result_type = "bool"
                return "bool"
            if left_type not in {"int", "float"} or right_type not in {"int", "float"}:
                raise SemanticError("arithmetic operators require numeric operands")
            if expression.operator == "%" and (left_type != "int" or right_type != "int"):
                raise SemanticError("remainder operator requires int operands")
            expression.result_type = "float" if "float" in {left_type, right_type} else "int"
            return expression.result_type
        if isinstance(expression, CallExpr):
            signature = self.functions.get(expression.name)
            if signature is None:
                raise SemanticError(f"use of undeclared function {expression.name!r}")
            return_type, parameter_types = signature
            if len(expression.arguments) != len(parameter_types):
                raise SemanticError(
                    f"function {expression.name!r} expects {len(parameter_types)} arguments, "
                    f"got {len(expression.arguments)}"
                )
            for argument, parameter_type in zip(expression.arguments, parameter_types):
                argument_type = self._expression_type(argument, scope)
                if not self._compatible(parameter_type, argument_type):
                    raise SemanticError(
                        f"function {expression.name!r} expects {parameter_type}, got {argument_type}"
                    )
            expression.result_type = return_type
            return return_type
        raise SemanticError("unsupported expression in ASAT")

    @staticmethod
    def _compatible(declared: str, actual: str) -> bool:
        return declared == actual or (declared == "float" and actual == "int")


@dataclass(frozen=True)
class IRValue:
    type_name: str
    operand: str


class LLVMBackend:
    LLVM_TYPES = {"int": "i64", "float": "double", "bool": "i1", "char": "i8", "str": "ptr"}
    ALIGNMENTS = {"int": 8, "float": 8, "bool": 1, "char": 1, "str": 8}

    def __init__(self):
        self.globals: list[str] = []
        self.strings: list[str] = []
        self.functions: dict[str, tuple[str, list[str]]] = {}
        self.temporary = 0
        self.label = 0
        self.scope: dict[str, tuple[str, str]] = {}
        self.lines: list[str] = []
        self.terminated = False

    def generate(self, program: Program) -> str:
        self.globals = [
            '@.fmt.int = private unnamed_addr constant [6 x i8] c"%lld\\0A\\00", align 1',
            '@.fmt.float = private unnamed_addr constant [4 x i8] c"%f\\0A\\00", align 1',
            '@.fmt.str = private unnamed_addr constant [4 x i8] c"%s\\0A\\00", align 1',
            '@.fmt.char = private unnamed_addr constant [4 x i8] c"%c\\0A\\00", align 1',
            '@.true = private unnamed_addr constant [5 x i8] c"true\\00", align 1',
            '@.false = private unnamed_addr constant [6 x i8] c"false\\00", align 1',
        ]
        self.strings = []
        functions = [node for node in program.nodes if isinstance(node, FunctionDecl)]
        function_ir = [self._emit_function(function) for function in functions]
        main_ir = self._emit_main(program)
        module = [
            "; Pythoc LLVM IR",
            *self.globals,
            "",
            "declare i32 @printf(ptr, ...)",
            "",
            *function_ir,
            main_ir,
        ]
        return "\n".join(module) + "\n"

    def _emit_function(self, function: FunctionDecl) -> str:
        arguments = ", ".join(
            f"{self.LLVM_TYPES[type_name]} %arg.{name}"
            for type_name, name in function.parameters
        )
        self.scope = {}
        self.lines = ["entry:"]
        self.temporary = 0
        self.label = 0
        self.terminated = False
        for type_name, name in function.parameters:
            pointer = self._new_temp()
            llvm_type = self.LLVM_TYPES[type_name]
            self._line(f"{pointer} = alloca {llvm_type}, align {self.ALIGNMENTS[type_name]}")
            self._line(
                f"store {llvm_type} %arg.{name}, ptr {pointer}, align {self.ALIGNMENTS[type_name]}"
            )
            self.scope[name] = (type_name, pointer)
        self._emit_block(function.body)
        if not self.terminated:
            self._line("unreachable")
            self.terminated = True
        body = "\n".join(f"  {line}" for line in self.lines)
        return (
            f"define {self.LLVM_TYPES[function.return_type]} @{function.name}({arguments}) {{\n"
            f"{body}\n}}"
        )

    def _emit_main(self, program: Program) -> str:
        self.scope = {}
        self.lines = ["entry:"]
        self.temporary = 0
        self.label = 0
        self.terminated = False
        for node in program.nodes:
            if not isinstance(node, FunctionDecl):
                self._emit_statement(node)
        if not self.terminated:
            self._line("ret i32 0")
            self.terminated = True
        body = "\n".join(f"  {line}" for line in self.lines)
        return f"define i32 @main() {{\n{body}\n}}"

    def _emit_block(self, statements: list[object]) -> bool:
        for statement in statements:
            if self.terminated:
                break
            self._emit_statement(statement)
        return self.terminated

    def _emit_statement(self, node: object) -> None:
        if isinstance(node, VarDecl):
            llvm_type = self.LLVM_TYPES[node.type_name]
            pointer = self._new_temp()
            self._line(f"{pointer} = alloca {llvm_type}, align {self.ALIGNMENTS[node.type_name]}")
            value = self._emit_expression(node.value)
            value = self._cast(value, node.type_name)
            self._line(
                f"store {llvm_type} {value.operand}, ptr {pointer}, align {self.ALIGNMENTS[node.type_name]}"
            )
            self.scope[node.name] = (node.type_name, pointer)
        elif isinstance(node, Assignment):
            type_name, pointer = self.scope[node.name]
            value = self._cast(self._emit_expression(node.value), type_name)
            self._line(
                f"store {self.LLVM_TYPES[type_name]} {value.operand}, ptr {pointer}, "
                f"align {self.ALIGNMENTS[type_name]}"
            )
        elif isinstance(node, PrintStmt):
            self._emit_print(self._emit_expression(node.value))
        elif isinstance(node, ReturnStmt):
            value = self._emit_expression(node.value)
            self._line(f"ret {self.LLVM_TYPES[value.type_name]} {value.operand}")
            self.terminated = True
        elif isinstance(node, IfStmt):
            self._emit_if(node)

    def _emit_if(self, statement: IfStmt) -> None:
        condition = self._emit_expression(statement.condition)
        then_label = self._new_label("if.then")
        else_label = self._new_label("if.else")
        end_label = self._new_label("if.end")
        false_target = else_label if statement.else_body else end_label
        outer_scope = self.scope
        self._line(
            f"br i1 {condition.operand}, label %{then_label}, label %{false_target}"
        )

        self._line(f"{then_label}:")
        self.scope = outer_scope.copy()
        self.terminated = False
        then_terminated = self._emit_block(statement.body)
        if not then_terminated:
            self._line(f"br label %{end_label}")

        else_terminated = False
        if statement.else_body:
            self._line(f"{else_label}:")
            self.scope = outer_scope.copy()
            self.terminated = False
            else_terminated = self._emit_block(statement.else_body)
            if not else_terminated:
                self._line(f"br label %{end_label}")

        self.scope = outer_scope
        self._line(f"{end_label}:")
        self.terminated = bool(statement.else_body) and then_terminated and else_terminated
        if self.terminated:
            self._line("unreachable")

    def _emit_expression(self, expression: object) -> IRValue:
        if isinstance(expression, IntegerExpr):
            return IRValue("int", str(expression.value))
        if isinstance(expression, FloatExpr):
            return IRValue("float", format(expression.value, ".17e"))
        if isinstance(expression, BoolExpr):
            return IRValue("bool", "1" if expression.value else "0")
        if isinstance(expression, CharExpr):
            return IRValue("char", str(ord(expression.value)))
        if isinstance(expression, StringExpr):
            return self._string_pointer(expression.value)
        if isinstance(expression, NameExpr):
            type_name, pointer = self.scope[expression.name]
            result = self._new_temp()
            self._line(
                f"{result} = load {self.LLVM_TYPES[type_name]}, ptr {pointer}, "
                f"align {self.ALIGNMENTS[type_name]}"
            )
            return IRValue(type_name, result)
        if isinstance(expression, UnaryExpr):
            operand = self._emit_expression(expression.operand)
            if expression.operator == "+":
                return operand
            result = self._new_temp()
            if operand.type_name == "float":
                self._line(f"{result} = fneg double {operand.operand}")
            else:
                self._line(f"{result} = sub i64 0, {operand.operand}")
            return IRValue(operand.type_name, result)
        if isinstance(expression, BinaryExpr):
            return self._emit_binary(expression)
        if isinstance(expression, CallExpr):
            return self._emit_call(expression)
        raise PythocError("unsupported expression in LLVM backend")

    def _emit_binary(self, expression: BinaryExpr) -> IRValue:
        left = self._emit_expression(expression.left)
        right = self._emit_expression(expression.right)
        if expression.operator in {"<", "<=", ">", ">=", "==", "!="}:
            if left.type_name != right.type_name:
                left = self._cast(left, "float")
                right = self._cast(right, "float")
            result = self._new_temp()
            if left.type_name == "float":
                predicate = {
                    "<": "olt", "<=": "ole", ">": "ogt", ">=": "oge",
                    "==": "oeq", "!=": "une",
                }[expression.operator]
                self._line(f"{result} = fcmp {predicate} double {left.operand}, {right.operand}")
            else:
                predicate = {
                    "<": "slt", "<=": "sle", ">": "sgt", ">=": "sge",
                    "==": "eq", "!=": "ne",
                }[expression.operator]
                llvm_type = self.LLVM_TYPES[left.type_name]
                self._line(
                    f"{result} = icmp {predicate} {llvm_type} {left.operand}, {right.operand}"
                )
            return IRValue("bool", result)

        result_type = "float" if "float" in {left.type_name, right.type_name} else "int"
        left = self._cast(left, result_type)
        right = self._cast(right, result_type)
        result = self._new_temp()
        if result_type == "float":
            operation = {"+": "fadd", "-": "fsub", "*": "fmul", "/": "fdiv"}[expression.operator]
            self._line(f"{result} = {operation} double {left.operand}, {right.operand}")
        else:
            operation = {"+": "add", "-": "sub", "*": "mul", "/": "sdiv", "%": "srem"}[
                expression.operator
            ]
            self._line(f"{result} = {operation} i64 {left.operand}, {right.operand}")
        return IRValue(result_type, result)

    def _emit_call(self, expression: CallExpr) -> IRValue:
        return_type, parameter_types = self.functions[expression.name]
        arguments = []
        for argument, parameter_type in zip(expression.arguments, parameter_types):
            value = self._cast(self._emit_expression(argument), parameter_type)
            arguments.append(f"{self.LLVM_TYPES[parameter_type]} {value.operand}")
        result = self._new_temp()
        self._line(
            f"{result} = call {self.LLVM_TYPES[return_type]} @{expression.name}"
            f"({', '.join(arguments)})"
        )
        return IRValue(return_type, result)

    def _cast(self, value: IRValue, target_type: str) -> IRValue:
        if value.type_name == target_type:
            return value
        if value.type_name == "int" and target_type == "float":
            result = self._new_temp()
            self._line(f"{result} = sitofp i64 {value.operand} to double")
            return IRValue("float", result)
        raise SemanticError(f"cannot convert {value.type_name} to {target_type}")

    def _emit_print(self, value: IRValue) -> None:
        if value.type_name == "int":
            self._line(f"call i32 (ptr, ...) @printf(ptr @.fmt.int, i64 {value.operand})")
        elif value.type_name == "float":
            self._line(f"call i32 (ptr, ...) @printf(ptr @.fmt.float, double {value.operand})")
        elif value.type_name in {"str", "char"}:
            if value.type_name == "char":
                extended = self._new_temp()
                self._line(f"{extended} = zext i8 {value.operand} to i32")
                self._line(f"call i32 (ptr, ...) @printf(ptr @.fmt.char, i32 {extended})")
            else:
                self._line(f"call i32 (ptr, ...) @printf(ptr @.fmt.str, ptr {value.operand})")
        elif value.type_name == "bool":
            selected = self._new_temp()
            self._line(f"{selected} = select i1 {value.operand}, ptr @.true, ptr @.false")
            self._line(f"call i32 (ptr, ...) @printf(ptr @.fmt.str, ptr {selected})")

    def _string_pointer(self, value: str) -> IRValue:
        name = f"@.str.{len(self.strings)}"
        encoded = value.encode("utf-8") + b"\0"
        escaped = "".join(
            chr(byte) if 32 <= byte <= 126 and byte not in {34, 92} else f"\\{byte:02X}"
            for byte in encoded
        )
        self.strings.append(
            f"{name} = private unnamed_addr constant [{len(encoded)} x i8] "
            f'c"{escaped}", align 1'
        )
        pointer = self._new_temp()
        self._line(
            f"{pointer} = getelementptr inbounds [{len(encoded)} x i8], "
            f"ptr {name}, i64 0, i64 0"
        )
        return IRValue("str", pointer)

    def _new_temp(self) -> str:
        value = f"%t{self.temporary}"
        self.temporary += 1
        return value

    def _new_label(self, prefix: str) -> str:
        value = f"{prefix}.{self.label}"
        self.label += 1
        return value

    def _line(self, value: str) -> None:
        self.lines.append(value)


def lex(source: str) -> list[Token]:
    return Lexer(source).lex()


def parse(source: str) -> Program:
    return Parser(lex(source)).parse()


def analyze(program: Program) -> Program:
    return SemanticAnalyzer().analyze(program)


def emit_llvm(source: str) -> str:
    program = analyze(parse(source))
    backend = LLVMBackend()
    backend.functions = {
        node.name: (
            node.return_type,
            [type_name for type_name, _ in node.parameters],
        )
        for node in program.nodes
        if isinstance(node, FunctionDecl)
    }
    ir = backend.generate(program)
    if backend.strings:
        lines = ir.splitlines()
        insertion_point = next(
            index for index, line in enumerate(lines) if line.startswith("declare ")
        )
        lines[insertion_point:insertion_point] = backend.strings
        ir = "\n".join(lines) + "\n"
    return ir


def _visual_studio_environment() -> Optional[dict[str, str]]:
    if sys.platform != "win32" or "LIB" in os.environ:
        return None
    installer = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    vswhere = installer / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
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
        raise LinkerError(f"could not locate Visual Studio C++ libraries:\n{details}")
    installation = query.stdout.strip()
    if not installation:
        return None
    developer_command = Path(installation) / "Common7" / "Tools" / "VsDevCmd.bat"
    if not developer_command.is_file():
        raise LinkerError(f"Visual Studio developer command script not found: {developer_command}")

    with tempfile.TemporaryDirectory(prefix="pythoc-vs-") as directory:
        script = Path(directory) / "activate.bat"
        script.write_text(
            f'@echo off\r\ncall "{developer_command}" -arch=x64 >nul\r\n'
            "if errorlevel 1 exit /b %errorlevel%\r\nset\r\n",
            encoding="utf-8",
        )
        activation = subprocess.run(
            [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", str(script)],
            text=True,
            capture_output=True,
        )
    if activation.returncode != 0:
        details = activation.stderr.strip() or activation.stdout.strip() or f"exit code {activation.returncode}"
        raise LinkerError(f"could not initialize Visual Studio linker libraries:\n{details}")
    environment = os.environ.copy()
    for line in activation.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key:
            environment[key] = value
    return environment


def _find_llvm() -> tuple[str, Optional[dict[str, str]]]:
    compiler = shutil.which("clang")
    if compiler is None:
        program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        installed_clang = program_files / "LLVM" / "bin" / "clang.exe"
        if installed_clang.is_file():
            compiler = str(installed_clang)
    if compiler is None:
        raise LinkerError(
            "LLVM Clang is required to compile .cpy files to native executables; "
            "install LLVM and make clang available on PATH"
        )
    return compiler, _visual_studio_environment()


def compile_source(
    source: str,
    output: Optional[Path] = None,
    emit_llvm_path: Optional[Path] = None,
) -> Path:
    llvm_ir = emit_llvm(source)
    if emit_llvm_path is not None:
        emit_llvm_path.write_text(llvm_ir, encoding="utf-8")
    if output is None:
        output = Path("program.exe")
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    compiler, environment = _find_llvm()
    with tempfile.TemporaryDirectory(prefix="pythoc-llvm-") as directory:
        ir_path = Path(directory) / "program.ll"
        ir_path.write_text(llvm_ir, encoding="utf-8")
        result = subprocess.run(
            [compiler, "-x", "ir", "-O2", str(ir_path), "-o", str(output)],
            text=True,
            capture_output=True,
            env=environment,
        )
    if result.returncode != 0:
        details = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
        raise LinkerError(f"LLVM compilation failed:\n{details}")
    if not output.is_file():
        raise LinkerError(f"LLVM did not create output file: {output}")
    return output


def compile_file(
    source_path: Path,
    output: Optional[Path] = None,
    emit_llvm_path: Optional[Path] = None,
) -> Path:
    source_path = Path(source_path)
    source = source_path.read_text(encoding="utf-8")
    if output is None:
        output = source_path.with_suffix(".exe")
    return compile_source(source, output=output, emit_llvm_path=emit_llvm_path)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compile Cython-style .cpy source to native code")
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--emit-llvm", type=Path, help="write generated LLVM IR without linking")
    args = parser.parse_args(argv)
    try:
        source = args.source.read_text(encoding="utf-8")
        llvm_ir = emit_llvm(source)
        if args.emit_llvm:
            args.emit_llvm.write_text(llvm_ir, encoding="utf-8")
            print(args.emit_llvm)
            return 0
        output = args.output or args.source.with_suffix(".exe")
        compile_source(source, output=output)
        print(output)
        return 0
    except (OSError, PythocError) as error:
        print(f"pythoc: error: {error}", file=sys.stderr)
        return 1
