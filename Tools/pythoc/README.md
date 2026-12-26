# Pythoc compiler

Pythoc is a small native compiler pipeline in this CPython repository. It supports typed declarations, arithmetic, recursive functions, conditionals, and printing. Its stages are:

1. character-based lexer;
2. parser producing an ASAT;
3. semantic analysis;
4. C backend;
5. native linker producing a `.exe`.

## Fibonacci example

```text
int fibonacci(int n) {
    if (n <= 1) {
        return n;
    }
    return fibonacci(n - 1) + fibonacci(n - 2);
}

print(fibonacci(10))
```

The program prints `55`.

## Compile

```powershell
python -m Tools.pythoc example\fibonacci.pyc -o example\fibonacci.exe
```

Generated C can be inspected without linking:

```powershell
python -m Tools.pythoc example\fibonacci.pyc --emit-c example\fibonacci.c
```

A Pythoc `.pyc` file contains source text; it is not CPython bytecode and should be passed to the Pythoc compiler rather than run with `python program.pyc`. A native compiler is required for linking. Pythoc searches for `clang-cl`, `cl`, `clang`, and `gcc`. On Windows, it also detects Visual Studio C++ Build Tools and initializes their compiler environment automatically.
