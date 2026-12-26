# Pythoc compiler

Pythoc is a small native compiler pipeline in this CPython repository. Its stages are:

1. character-based lexer;
2. parser producing an ASAT;
3. semantic analysis;
4. C backend;
5. native linker producing a `.exe`.

## Example source

```text
int result = 5 + 2 * 3
float ratio = 1.5
str text = "Ciąg znaków"
char letter = 'A'
bool enabled = true

print(result)
print(ratio)
print(text)
print(letter)
print(enabled)
```

## Compile

```powershell
python -m Tools.pythoc program.pth -o program.exe
```

Generated C can be inspected without linking:

```powershell
python -m Tools.pythoc program.pth --emit-c program.c
```

A native compiler is required for linking. Pythoc searches for `clang-cl`, `cl`, `clang`, and `gcc`. On Windows, it also detects Visual Studio C++ Build Tools and initializes their compiler environment automatically.
