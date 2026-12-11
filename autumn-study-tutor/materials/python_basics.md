# Python basics

## Variables and types

A variable is a name that refers to a value. Python is dynamically typed: the type belongs to the value, not to the name.
Common built-in types: int (3), float (3.0), str ("hi"), bool (True/False), list ([1, 2]), dict ({"a": 1}), tuple ((1, 2)), None.

Lists are mutable (can be changed in place); tuples and strings are immutable.

## Conditionals

```python
if score >= 90:
    grade = "A"
elif score >= 75:
    grade = "B"
else:
    grade = "C"
```
Indentation defines the block. Only the first true branch runs.

## Loops

### for loops
A for loop iterates over the items of any iterable:
```python
for name in ["Ada", "Alan"]:
    print(name)
for i in range(3):   # 0, 1, 2 (stop value is excluded)
    print(i)
```

### while loops
A while loop repeats as long as its condition is true. Forgetting to update the condition variable creates an infinite loop.
```python
n = 3
while n > 0:
    n -= 1
```
`break` leaves the loop immediately; `continue` skips to the next iteration.

## Functions

Functions are defined with `def`, take parameters and `return` a value (or None if there is no return).
```python
def area(width, height=1):
    return width * height
```
`height=1` is a default argument. Variables created inside a function are local to it (scope).

A common bug: using a mutable default like `def f(items=[])`. The same list is shared between calls; use `items=None` and create the list inside.

## Lists and dictionaries

- `len(xs)` gives the length; indexing starts at 0; `xs[-1]` is the last item.
- Slicing: `xs[1:3]` gives items at index 1 and 2.
- List comprehension: `[x * x for x in range(5) if x % 2 == 0]` → [0, 4, 16].
- Dictionaries map keys to values: `ages = {"Ada": 36}`; `ages.get("Bob", 0)` returns 0 when the key is missing instead of raising KeyError.

## Errors and exceptions

Use try/except to handle errors you expect:
```python
try:
    x = int(text)
except ValueError:
    x = 0
```
Catch specific exceptions, not a bare `except:`, so real bugs are not hidden.
