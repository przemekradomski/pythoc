# Pythoc

Pythoc is a statically typed, Cython-inspired language that compiles a supported
`.cpy` source subset to LLVM IR and then uses LLVM Clang to produce a native
executable. The compiler does not generate C source.

## Supported syntax

```cython
cdef int fibonacci(int n):
    if n <= 1:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)

print(fibonacci(10))
```

`cdef` declarations support `int`, `float`, `bool`, `str`, and `char`. The
current subset also supports typed functions, recursive calls, `if`/`else`,
arithmetic, comparisons, and `print`.

## Compile

Install LLVM with Clang available as `clang` on `PATH` (on Windows, for
example, run `winget install --id LLVM.LLVM`), then run:

```powershell
python -m Tools.pythoc example\fibonacci.cpy -o example\fibonacci.exe
.\example\fibonacci.exe
```

The program prints `55`. To inspect the generated LLVM IR without linking:

```powershell
python -m Tools.pythoc example\fibonacci.cpy --emit-llvm example\fibonacci.ll
```

`.cpy` files contain Pythoc source code. They are not Python `.pyc` bytecode
files and should be compiled with Pythoc, not run directly with CPython.
