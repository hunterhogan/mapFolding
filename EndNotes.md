# Notes about the code

## absurd

`getTotalLeaves`: this check is one-degree short of absurd, but three lines of early absurdity is better than invalid output later. I'd add more checks if I could think of more. Fail early.

## arrayWorkbench

(AI generated "explanation")

`arrayWorkbench` is one disk-backed allocation partitioned into named views for `bitsAlfa`,
`bitsZulu`, and reusable scratch space, `toPrepArea`. Most NumPy operations target these views with
`out=`, reusing the workbench instead of allocating a new full-length result. Slice assignment also
writes through a view; assigning a new object to a view name would merely rebind the name.

`ShapeArray` and `ShapeSlicer` centralize the physical layout, so axes or scratch lanes can be
rearranged without changing the analysis's semantic access names.

## joinArcs

Most implementations perform the "join arcs" part by destroying or modifying data, so it must be the
last of the four analyses. After each analysis, the valid arcCodes are recorded: one per "bucket". In
my crude measurements, join arcs used fewer buckets than the other three analyses. Therefore, for
reasons that don't matter anymore, the NumPy version doesn't destroy the data and it runs first.

## prefixNotation

(AI generated "explanation")

The comments in [`matrixMeandersNumPy`](mapFolding/algorithms/matrixMeandersNumPy.py) state each
formula in prefix notation: the operator comes first, and its two operands follow. An operand is a
variable, a constant, or another operator with its own two operands. The notation needs neither
parentheses nor rules of precedence.

| Python | Prefix notation |
| --- | --- |
| `bitsZulu << 1` | `<< bitsZulu 1` |
| `bitsAlfa \| (bitsZulu << 1)` | `\| bitsAlfa << bitsZulu 1` |
| `((bitsAlfa \| (bitsZulu << 1)) << 2) \| 3` | `\| << \| bitsAlfa << bitsZulu 1 2 3` |

To read a formula, start at the rightmost operator and move left. Each operator takes the next two
operands to its right, and its result replaces all three. The last formula in the table is the "Add a
loop" analysis, and each operator becomes one NumPy call:

```python
XshiftLeft(bitsZulu, 1, out=toPrepArea)			# << bitsZulu 1
X_or(bitsAlfa, toPrepArea, out=toPrepArea)		# | bitsAlfa ...
XshiftLeft(toPrepArea, 2, out=toPrepArea)		# << ... 2
X_or(toPrepArea, 3, out=toPrepArea)				# | ... 3
```

### Why prefix notation is useful

A NumPy ufunc call is already in prefix notation: `X_or(bitsAlfa, toPrepArea)` is `| bitsAlfa toPrepArea`.
The formula therefore lists the calls to write, and you can compare the formula to the code one
operator at a time.

The notation also shows the cost in memory. In a Python expression, such as
`((bitsAlfa | (bitsZulu << 1)) << 2) | 3`, NumPy allocates intermediate arrays that no identifier
names. Each intermediate array has one element for each arc code. With `out=`, `toPrepArea` holds
every intermediate result, unless the formula needs a stack.

### When a formula needs a stack

A stack is an intermediate result that waits while the other operand is calculated. The test is the
shape of the formula:

- If every operator has at least one operand that is a variable or a constant, `toPrepArea` is enough.
- If both operands of an operator are calculated, one of them waits in a second array.

The number of times that a formula names a variable does not decide the question. `bitsAlfa` and
`bitsZulu` stay in memory, so an operator can read either one again at no cost. For example,
`| ^ & bitsAlfa 1 1 bitsAlfa` names `bitsAlfa` twice and needs no stack, but
`| << bitsAlfa 2 << bitsZulu 3` names each variable once and needs one.

### Eliminate a stack with algebra

An equivalent formula can have a different shape. These identities are useful:

- Factor a shift: `(x << 2) | (y << 5)` equals `(x | (y << 3)) << 2`.
- Delay a right shift: `x | (y >> 2)` equals `((x << 2) | y) >> 2`. After the change, `y` is a plain
  variable. The left shift needs two more bits, so check the width of the integer.
- Reorder the operands of `|`, `&`, `^`, `+`, and `*`.
- Replace `|` with `+` if the operands never have a 1 in the same column. You can then use carrying.

"Drag an end up" shows the method. The formula from the algorithm has three calculated operands, so
an operand waits at each `|`:

```text
(1 - (bitsZulu & 1)) | (bitsAlfa << 2) | (bitsZulu >> 1)
```

Delay the right shift, and `bitsZulu` becomes a plain variable. An operand waits only once:

```text
((((1 - (bitsZulu & 1)) | (bitsAlfa << 2)) << 1) | bitsZulu) >> 1
>> | << | (- 1 & bitsZulu 1) << bitsAlfa 2 1 bitsZulu 1
```

The remaining stack holds only one bit of information: whether `bitsZulu` is even. In
`(bitsAlfa << 3) | bitsZulu`, the 1's column is the last bit of `bitsZulu`, and the 2's column is always 0.
Flip the 1's column and add 1. If `bitsZulu` is even, the 1 carries into the 2's column. If `bitsZulu` is
odd, the 1 stays in the 1's column, and the right shift discards it. No operand waits, and this is the
formula in the code:

```text
((((bitsAlfa << 3) | bitsZulu) ^ 1) + 1) >> 1
>> + ^ | << bitsAlfa 3 bitsZulu 1 1 1
```

The formula in the code for "Drag an end down" also has no stack. `arcCode` is still in memory, and it equals
`bitsAlfa + 2 * bitsZulu`. A mask keeps the last bit of `bitsAlfa` and all of `bitsZulu`:

```text
(((((arcCode & (2 * bitsLocator + 1)) ^ 1) + bitsZulu + bitsZulu) << 3) | bitsAlfa) >> 2
>> | << + + ^ & arcCode + * 2 bitsLocator 1 1 bitsZulu bitsZulu 3 bitsAlfa 2
```

`bitsLocator` is one integer, not an array, so calculating the mask does not need a stack.

## sortingDimensions

I previously sorted the dimensions for a few reasons that may or may not be valid:

1. After empirical testing, I believe that (2,10), for example, computes significantly faster than (10,2).
2. Standardization, generally.
3. If I recall correctly, after empirical testing, I concluded that sorted dimensions always leads to
non-negative values in the connection graph, but if the dimensions are not in ascending order of magnitude,
the connection graph might have negative values, which as far as I know, is not an inherent problem, but the
negative values propagate into other data structures, which requires the datatypes to hold negative values,
which means I cannot optimize the bit-widths of the datatypes as easily. (And optimized bit-widths helps with
performance.)

Furthermore, now that the package includes OEIS A000136, 1 x N stamps/maps, sorting could distort results.

## TypeAlias

Use `type` by default. Switch to `TypeAlias` whenever it promotes self-documenting code, especially through semiotics. For example, `dimension = DimensionIndex(2)` is more self-documenting than `dimension = int(2)`.

## unambiguousInput

Be nice to callers at the input boundary. When a value has one clear interpretation but arrives in
the wrong Python type, normalize the representation before validating the value. An integer written
as a `str`, such as `'7'`, or supplied as an integral `float`, such as `7.0`, should not halt a
computation solely because of the representation. Do not guess an intended value or round a
fractional value to make the input acceptable.

In [`oeisIDfor_n`](mapFolding/oeis/_byID.py), values that are not already an `int` pass through
`hunterMakesPy.parseParameters.intInnit`. The function adopts the converted value when the result
contains exactly one integer, then requires a non-negative index and checks the sequence's offset.
Normalization preserves these domain checks; it does not replace them. Unsupported input still
raises an error.

Use the existing conversion and normalization functions in `hunterMakesPy.parseParameters` and
`hunterMakesPy.dataStructures` where applicable instead of implementing another parser.
