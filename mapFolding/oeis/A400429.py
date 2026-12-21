"""Evaluate the A005315 formula family and its semi-meander diagonal extensions.

(AI generated docstring)

A005315 counts closed, one-component meanders [1]. With the default value of `次n`,
`boxOfA005315of[j]` supplies two consecutive A005315 values for each included
suffix j = 1, …, 11.

	boxOfA005315of[j](2*j)     = A005315(j)
	boxOfA005315of[j](2*j + 1) = A005315(j + 1)

Thus, for 2 <= j <= 11, the two neighboring formulas agree at the shared value.

	boxOfA005315of[j-1](2*j - 1) = boxOfA005315of[j](2*j) = A005315(j).

These are mathematical equalities; A005315 denotes the OEIS sequence, not an
additional callable in this module. For example, `A005315of3(7)` and `A005315of4(8)`
both return A005315(4) = 42. `boxOfA005315of[j]` selects an existing function.
The suffix-zero function is a separate base case, not a triangle diagonal.

Diagonal interpretation and proof status
---------------------------------------
Write f_j(x) for the value of the fixed-j expression at its default offset, and
D_j(n) = T(n, floor(n/2) - j + 1) for the actual A400429 counting diagonal [2].
Its winding number is n - 2*j, and its domain is n >= 2*j.

For j = 1, ..., 4, f_j(n) = D_j(n) is proved throughout that domain. The j = 1
formula has the exceptional first value D_1(2) = 1, followed by the constant 2.
The second diagonal has an independent cut proof [3]. The third and fourth formulas
are proved by the exact finite-transfer certificates of Zhang and Ma [4].
For j = 5, ..., 11, the A005315 anchor values agree with the known sequence,
but equality with the entire counting diagonal remains conjectural. The general
fixed-j theorem proves eventual quasipolynomiality; it does not certify every
stored higher formula or eliminate possible initial exceptions.

Input and representation
------------------------
`x` is the semi-meander row index at the default offset. The suffix selects the
fixed formula; changing `次n` only translates its input origin. It does not
select another diagonal or coefficient table. The A005315 identities and the
diagonal interpretation above use the default `次n`.

For j >= 3, let N_j(z) and Q_j(z) have the stored `numerator` and `denominator`
coefficients in ascending order of degree. The implementation evaluates

	f_j(2*j + t) = 2 * [z^t] N_j(z) / Q_j(z),    t >= 0.

`crunchCoefficients` consumes every coefficient of `numerator` in order, then zeros.
The external factor 2 is part of the formula; in the status report's normalized
numerator convention, P_j = 2*N_j. This is an exact recurrence implementation of
the rational coefficient representation, not a compact formula uniform in j.
Each supplied `denominator` has constant coefficient one. Input preconditions
are documented below; no additional validation is performed.

Contents
--------
Coefficient evaluation
	crunchCoefficients
		Evaluate a rational-series coefficient from polynomial coefficients.
A005315 formulas and diagonal extensions
	A005315of0
		Evaluate the separate base-case expression.
	A005315of1
		Evaluate the first fixed-diagonal expression.
	A005315of10
		Evaluate the conjectured tenth fixed-diagonal expression.
	A005315of11
		Evaluate the conjectured eleventh fixed-diagonal expression.
	A005315of2
		Evaluate the proved second fixed-diagonal expression.
	A005315of3
		Evaluate the proved third fixed-diagonal expression.
	A005315of4
		Evaluate the proved fourth fixed-diagonal expression.
	A005315of5
		Evaluate the conjectured fifth fixed-diagonal expression.
	A005315of6
		Evaluate the conjectured sixth fixed-diagonal expression.
	A005315of7
		Evaluate the conjectured seventh fixed-diagonal expression.
	A005315of8
		Evaluate the conjectured eighth fixed-diagonal expression.
	A005315of9
		Evaluate the conjectured ninth fixed-diagonal expression.
Variables
	boxOfA005315of
		Select an existing formula by its suffix index.

References
----------
[1] OEIS A005315, closed meandric numbers.
	https://oeis.org/A005315
[2] OEIS A400429, semi-meanders by crossings and winding number.
	https://oeis.org/A400429
[3] Wenlin Zhang and Haobo Ma, The second semi-meander diagonal: a cut proof,
	manuscript dated 1 October 2026.
	`archive/matrixMeanders/proofs/A400429 diagonal 2 proof.pdf`.
[4] Wenlin Zhang and Haobo Ma, Semi-meanders with a fixed winding deficit:
	the third and fourth diagonals of A400429, manuscript dated 6 October 2026, Theorems 1 and 2.
	`archive/matrixMeanders/proofs/A400429 diagonals 3 and 4 proof.pdf`.
"""
from __future__ import annotations

from itertools import chain, repeat
from mapFolding.beDRY import binomial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from hunterMakesPy import CallableFunction

#================== Sausage making =========================================================

def crunchCoefficients(次coefficient: int, numerator: tuple[int, ...], denominator: tuple[int, ...]) -> int:
	"""Return the rational-series coefficient at `次coefficient`, assuming Q(0) = 1.

	(AI generated docstring)

	The tuples give polynomial coefficients in ascending order of degree. With
	N_i = `numerator[i]` while that entry exists and N_i = 0 afterward, the recurrence is

		a_i = N_i - sum(denominator[h] * a_(i-h),
						h = 1, ..., min(i, len(denominator) - 1)).

	The single `neverEndingNumerator` iterator is created before the loop and
	advanced once per coefficient. Every `numerator` entry is consumed in order;
	later entries are not ignored and the first entry is not repeated.

	Parameters
	----------
	次coefficient : int
		Nonnegative, zero-based coefficient index. A negative index leaves the
		accumulator empty and raises `IndexError` at the return statement.
	numerator : tuple[int, ...]
		Coefficients of `numerator` from constant term upward. An empty tuple means zero.
	denominator : tuple[int, ...]
		Coefficients of `denominator` from constant term upward, with `denominator[0] == 1`.
		The constant coefficient is assumed, not validated or used as a divisor.
		An empty `denominator` is outside this contract; the implementation then
		subtracts no recurrence terms.

	Returns
	-------
	coefficient : int
		The coefficient at the requested index, evaluated with exact integer arithmetic.

	"""
	neverEndingNumerator: chain[int] = chain(numerator, repeat(0))
	boxOfCoefficients: list[int] = []
	while len(boxOfCoefficients) <= 次coefficient:
		boxOfCoefficients.append(next(neverEndingNumerator) - sum(
			denominator[degree] * boxOfCoefficients[-degree] for degree in range(1, min(len(denominator), len(boxOfCoefficients) + 1))
		))
	return boxOfCoefficients[-1]

#================== A005315 formulas and diagonal extensions =========================================================

def A005315of0(x: int, 次n: int = 0) -> int:
	"""Return the special base value 1 when `x >= 2*次n`.

	(AI generated docstring)

	At the default offset, `x = 0` and `x = 1` give A005315(0) = A005315(1) = 1.
	This is the separate base case; there is no D_0 diagonal in the stated triangle.
	Later inputs still return 1 and do not extend the A005315 sequence.

	`次n` translates the input origin without changing the expression. SymPy's
	`binomial` also returns 1 for a negative upper argument when the lower argument is 0.
	"""
	return int(binomial(x - 2 * 次n, 0))

def A005315of1(x: int, 次n: int = 1) -> int:
	"""Return A005315(1) = 1 at `x = 2` and A005315(2) = 2 at `x = 3`.

	This is a kind of "cycle" around 0 or something. Based on the other functions the following
	two statements should be valid. But, without an expression to `return 1`, the first statement
	would fail.

		```python
		x = 1
		countTotal: int = A005315of1(x * 2)
		x = 2
		countTotal: int = A005315of1(x * 2 - 1)
		```
	"""
	x -= 2 * 次n
	return 2 - 0**x

def A005315of2(x: int, 次n: int = 2) -> int:
	"""Return A005315(2) at `x = 4` and A005315(3) at `x = 5`.

	(AI generated docstring)

	With the default offset, this is the proved second diagonal for every `x >= 4`.

		D_2(x) = (x*x + 2*x + (x % 2) - 20) / 2.

	The `sympy_binomial` expression below is exactly equivalent on that domain. The
	quasipolynomial has degree 2 and minimal period 2; the independent cut proof
	and its reported Lean formalization are described in reference [1].

	Use `x >= 2*次n`. Changing `次n` only translates the same expression.
	The intended domain is not checked. Smaller inputs also evaluate using
	SymPy's extension of `binomial` to negative upper arguments.

	References
	----------
	[1] Wenlin Zhang and Haobo Ma, The second semi-meander diagonal: a cut proof,
		manuscript dated 1 October 2026.
		`archive/matrixMeanders/proofs/A400429 diagonal 2 proof.pdf`.
	"""
	x -= 2 * 次n
	return 2 * ((int(binomial((x + 6) // 2, 2)) + int(binomial((x + 7) // 2, 2))) - 5)

def A005315of3(x: int, 次n: int = 3) -> int:
	"""Return A005315(3) at `x = 6` and A005315(4) at `x = 7`.

	(AI generated docstring)

	With the default offset, these values are 8 and 42.
	For t = `x - 2*次n` >= 0, return 2*[z^t] N(z)/Q(z), where N and Q have the
	stored `numerator` and `denominator` coefficients in ascending order of degree.
	`crunchCoefficients` consumes all coefficients of `numerator` in order, then zeros.

	The identity with D_3(x) is proved for every `x >= 6` by Zhang and Ma,
	Theorem 1 [1]. The stored rational function agrees exactly with
	`archive/matrixMeanders/proofs/A400429 diagonals 3 and 4/certificate3.json`.

	Parameters
	----------
	x : int
		Row input at the default offset; use `x >= 2*次n`. A negative shifted input
		raises `IndexError` in `crunchCoefficients`.
	次n : int = 3
		Input-origin offset. Changing it translates this fixed formula without
		selecting another coefficient table. The identities above use the default.

	Returns
	-------
	countTotal : int
		Twice the rational-series coefficient at `x - 2*次n`.

	References
	----------
	[1] Wenlin Zhang and Haobo Ma, Semi-meanders with a fixed winding deficit:
		the third and fourth diagonals of A400429, manuscript dated 6 October 2026, Theorem 1.
		`archive/matrixMeanders/proofs/A400429 diagonals 3 and 4 proof.pdf`.
	"""
	numerator: tuple[int, ...] = (4, 17, 17, -5, -22, -13, 6, 9, 1, -1)
	denominator: tuple[int, ...] = (1, -1, -3, 2, 4, 0, -4, -2, 3, 1, -1)
	return 2 * crunchCoefficients(x - 2 * 次n, numerator, denominator)

def A005315of4(x: int, 次n: int = 4) -> int:
	"""Return A005315(4) at `x = 8` and A005315(5) at `x = 9`.

	(AI generated docstring)

	With the default offset, these values are 42 and 262.
	For t = `x - 2*次n` >= 0, return 2*[z^t] N(z)/Q(z), where N and Q have the
	stored `numerator` and `denominator` coefficients in ascending order of degree.
	`crunchCoefficients` consumes all coefficients of `numerator` in order, then zeros.

	The identity with D_4(x) is proved for every `x >= 8` by Zhang and Ma,
	Theorem 1 [1]. The stored rational function agrees exactly with
	`archive/matrixMeanders/proofs/A400429 diagonals 3 and 4/certificate4.json`.

	Parameters
	----------
	x : int
		Row input at the default offset; use `x >= 2*次n`. A negative shifted input
		raises `IndexError` in `crunchCoefficients`.
	次n : int = 4
		Input-origin offset. Changing it translates this fixed formula without
		selecting another coefficient table. The identities above use the default.

	Returns
	-------
	countTotal : int
		Twice the rational-series coefficient at `x - 2*次n`.

	References
	----------
	[1] Wenlin Zhang and Haobo Ma, Semi-meanders with a fixed winding deficit:
		the third and fourth diagonals of A400429, manuscript dated 6 October 2026, Theorem 1.
		`archive/matrixMeanders/proofs/A400429 diagonals 3 and 4 proof.pdf`.
	"""
	numerator: tuple[int, ...] = (21, 131, 292, 320, 118, -102, -89, 107, 193, 37, -196, -226, -8, 217, 199, 5, -106, -58, 14, 19, -2, -4)
	denominator: tuple[int, ...] = (1, 0, -4, -2, 6, 8, -3, -12, -4, 8, 10, 0, -10, -8, 4, 12, 3, -8, -6, 2, 4, 0, -1)
	return 2 * crunchCoefficients(x - 2 * 次n, numerator, denominator)

def A005315of5(x: int, 次n: int = 5) -> int:
	"""Return A005315(5) at `x = 10` and A005315(6) at `x = 11`.

	(AI generated docstring)

	With the default offset, these values are 262 and 1828.
	For t = `x - 2*次n` >= 0, return 2*[z^t] N(z)/Q(z), where N and Q have the
	stored `numerator` and `denominator` coefficients in ascending order of degree.
	`crunchCoefficients` consumes all coefficients of `numerator` in order, then zeros.

	The identity with the whole counting diagonal D_5(x), `x >= 10`, remains
	conjectural. Exact recurrence evaluation and verified anchor values do not
	constitute an all-input counting proof. The general eventual theorem does
	not identify this particular `numerator` with the counting sequence.

	Parameters
	----------
	x : int
		Row input at the default offset; use `x >= 2*次n`. A negative shifted input
		raises `IndexError` in `crunchCoefficients`.
	次n : int = 5
		Input-origin offset. Changing it translates this fixed formula without
		selecting another coefficient table. The identities above use the default.

	Returns
	-------
	countTotal : int
		Twice the rational-series coefficient at `x - 2*次n`.

	"""
	numerator: tuple[int, ...] = (131, 1045, 3505, 7365, 11088, 13643, 15743, 19375, 24467, 28832, 29618, 27221, 24022, 22856, 22893, 21943
		, 18107, 12913, 8487, 6688, 6968, 7669, 6451, 3172, -106, -796, 830, 2166, 1217, -1102, -2348, -1422, 384, 1113, 472, -306, -329
		, 50, 187, 66, -31, -21)
	denominator: tuple[int, ...] = (1, 1, -3, -6, 0, 12, 11, -7, -20, -9, 16, 23, 3, -24, -25, 3, 27, 22, -5, -21, -17, 0, 17, 21, 5, -22
		, -27, -3, 25, 24, -3, -23, -16, 9, 20, 7, -11, -12, 0, 6, 3, -1, -1)
	return 2 * crunchCoefficients(x - 2 * 次n, numerator, denominator)

def A005315of6(x: int, 次n: int = 6) -> int:
	"""Return A005315(6) at `x = 12` and A005315(7) at `x = 13`.

	(AI generated docstring)

	With the default offset, these values are 1828 and 13820.
	For t = `x - 2*次n` >= 0, return 2*[z^t] N(z)/Q(z), where N and Q have the
	stored `numerator` and `denominator` coefficients in ascending order of degree.
	`crunchCoefficients` consumes all coefficients of `numerator` in order, then zeros.

	The identity with the whole counting diagonal D_6(x), `x >= 12`, remains
	conjectural. Exact recurrence evaluation and verified anchor values do not
	constitute an all-input counting proof. The general eventual theorem does
	not identify this particular `numerator` with the counting sequence.

	Parameters
	----------
	x : int
		Row input at the default offset; use `x >= 2*次n`. A negative shifted input
		raises `IndexError` in `crunchCoefficients`.
	次n : int = 6
		Input-origin offset. Changing it translates this fixed formula without
		selecting another coefficient table. The identities above use the default.

	Returns
	-------
	countTotal : int
		Twice the rational-series coefficient at `x - 2*次n`.

	"""
	numerator: tuple[int, ...] = (914, 7824, 28951, 70374, 131821, 219341, 348589, 543932, 809543, 1146019, 1543605, 2021443, 2573226
		, 3209519, 3885355, 4599005, 5294304, 5989069, 6613316, 7187300, 7630393, 7984353, 8159826, 8212490, 8074707, 7845946, 7458601
		, 6990493, 6382701, 5752357, 5067573, 4409142, 3724871, 3091282, 2494169, 1992761, 1543511, 1161373, 828437, 579319, 395908, 265461
		, 161724, 90174, 44714, 19092, 4723, 3986, 9962, 11318, 3272, -4435, -2103, 7161, 11298, 4224, -5661, -7070, -235, 4287, 1607
		, -2496, -2395, 168, 1128, 399, -191, -131)
	denominator: tuple[int, ...] = (1, 1, -3, -6, 1, 13, 8, -13, -20, 3, 26, 15, -15, -28, -7, 19, 21, -2, -18, -8, 3, 3, 3, 18, 11, -21
		, -30, 7, 38, 9, -30, -27, 14, 27, 0, -27, -14, 27, 30, -9, -38, -7, 30, 21, -11, -18, -3, -3, -3, 8, 18, 2, -21, -19, 7, 28, 15, -15
		, -26, -3, 20, 13, -8, -13, -1, 6, 3, -1, -1)
	return 2 * crunchCoefficients(x - 2 * 次n, numerator, denominator)

def A005315of7(x: int, 次n: int = 7) -> int:
	"""Return A005315(7) at `x = 14` and A005315(8) at `x = 15`.

	(AI generated docstring)

	With the default offset, these values are 13820 and 110954.
	For t = `x - 2*次n` >= 0, return 2*[z^t] N(z)/Q(z), where N and Q have the
	stored `numerator` and `denominator` coefficients in ascending order of degree.
	`crunchCoefficients` consumes all coefficients of `numerator` in order, then zeros.

	The identity with the whole counting diagonal D_7(x), `x >= 14`, remains
	conjectural. Exact recurrence evaluation and verified anchor values do not
	constitute an all-input counting proof. The general eventual theorem does
	not identify this particular `numerator` with the counting sequence.

	Parameters
	----------
	x : int
		Row input at the default offset; use `x >= 2*次n`. A negative shifted input
		raises `IndexError` in `crunchCoefficients`.
	次n : int = 7
		Input-origin offset. Changing it translates this fixed formula without
		selecting another coefficient table. The identities above use the default.

	Returns
	-------
	countTotal : int
		Twice the rational-series coefficient at `x - 2*次n`.

	"""
	numerator: tuple[int, ...] = (6910, 62387, 255447, 732514, 1697318, 3550062, 6912599, 12817723, 22487914, 37870341, 61194477, 96088195
		, 146084579, 216942629, 313418857, 444004118, 614165342, 835414736, 1112495985, 1459877991, 1879091953, 2387205141, 2979068595
		, 3673893407, 4455730501, 5345817884, 6313017384, 7380828088, 8499435801, 9696621355, 10901894881, 12149553821, 13348375058
		, 14543479037, 15625919882, 16655346154, 17509338013, 18265759765, 18795542254, 19196567157, 19339340669, 19340996881, 19078018703
		, 18683312734, 18043556928, 17301169206, 16355942666, 15351995488, 14202279494, 13043844847, 11802471533, 10601228772, 9376490411
		, 8231057902, 7110155125, 6094443278, 5136597975, 4294559793, 3527203195, 2872583117, 2295648513, 1818306783, 1411350701
		, 1085164884, 816386442, 608014500, 442193519, 318080740, 222952747, 154522362, 104101509, 69192452, 44470115, 28220602, 17334265
		, 10474730, 5961689, 3274593, 1703283, 872957, 362880, 81098, -53832, -88461, -89369, -71436, -34763, -5931, 223, -16171, -13728
		, 16990, 45314, 28534, -13524, -24418, 3364, 24025, 9092, -11648, -10983, 2150, 6391, 1824, -1321, -914)
	denominator: tuple[int, ...] = (1, 1, -2, -5, 0, 9, 5, -10, -14, 6, 19, 7, -14, -13, 5, 12, 7, -7, -6, -7, -2, -5, 4, 13, -2, -21, -19
		, 34, 34, -4, -43, 5, 45, 18, -28, -36, 17, 11, 4, -35, -12, -7, 7, 2, -1, 21, -7, -6, -14, 62, 40, -16, -66, 0, 66, 16, -40, -62, 14
		, 6, 7, -21, 1, -2, -7, 7, 12, 35, -4, -11, -17, 36, 28, -18, -45, -5, 43, 4, -34, -34, 19, 21, 2, -13, -4, 5, 2, 7, 6, 7, -7, -12, -5
		, 13, 14, -7, -19, -6, 14, 10, -5, -9, 0, 5, 2, -1, -1)
	return 2 * crunchCoefficients(x - 2 * 次n, numerator, denominator)

def A005315of8(x: int, 次n: int = 8) -> int:
	"""Return A005315(8) at `x = 16` and A005315(9) at `x = 17`.

	(AI generated docstring)

	With the default offset, these values are 110954 and 933458.
	For t = `x - 2*次n` >= 0, return 2*[z^t] N(z)/Q(z), where N and Q have the
	stored `numerator` and `denominator` coefficients in ascending order of degree.
	`crunchCoefficients` consumes all coefficients of `numerator` in order, then zeros.

	The identity with the whole counting diagonal D_8(x), `x >= 16`, remains
	conjectural. Exact recurrence evaluation and verified anchor values do not
	constitute an all-input counting proof. The general eventual theorem does
	not identify this particular `numerator` with the counting sequence.

	Parameters
	----------
	x : int
		Row input at the default offset; use `x >= 2*次n`. A negative shifted input
		raises `IndexError` in `crunchCoefficients`.
	次n : int = 8
		Input-origin offset. Changing it translates this fixed formula without
		selecting another coefficient table. The identities above use the default.

	Returns
	-------
	countTotal : int
		Twice the rational-series coefficient at `x - 2*次n`.

	"""
	numerator: tuple[int, ...] = (55477, 522206, 2314852, 7471768, 19845175, 47664132, 105511467, 220734152, 435909251, 826407875
		, 1502611971, 2651001737, 4524555184, 7537371103, 12217239841, 19411527238, 30128939445, 45976116630, 68737186239, 101266013711
		, 146490318702, 209181127571, 293805350485, 407915661337, 557830084054, 754912947286, 1007387371871, 1331569436705, 1737130312886
		, 2246504820883, 2869546358830, 3635899237637, 4553198109494, 5659249126936, 6955677829343, 8489231163574, 10250180937749
		, 12294915897183, 14595543388606, 17218876167410, 20110862910882, 23349916296285, 26847295832420, 30694896981498, 34761016540896
		, 39153970398333, 43692148873134, 48504453274216, 53354693593977, 58397737526404, 63341372589368, 68372690919594, 73145694166130
		, 77886171162671, 82200474756306, 86358862413407, 89929582059469, 93231305165567, 95806401300650, 98023056543178, 99411380180126
		, 100386432986488, 100479854077248, 100146854813082, 98933178672275, 97323433038506, 94887891228681, 92126572423407, 88641822894790
		, 84932996063389, 80639045240999, 76242125382447, 71419475544542, 66620644915379, 61560572121803, 56643470005312, 51619789885854
		, 46839419281071, 42085302108175, 37648360370911, 33340766543000, 29394172903268, 25646926792428, 22274916848864, 19140009263776
		, 16368753855948, 13844321289339, 11652122756448, 9694725731144, 8025297891177, 6564067328340, 5340528996273, 4290820852302
		, 3428343162878, 2703319331421, 2119184725599, 1638291420263, 1258694933209, 952870437593, 716602748829, 530491087772, 389941392839
		, 281820856795, 202127761164, 142343146064, 99408972953, 68053542826, 46164856903, 30637986432, 20128338644, 12904272453
		, 8180686055, 5047021353, 3075354112, 1815881644, 1058219631, 596380602, 332489813, 178073551, 94830514, 49485744, 26787811
		, 14177989, 7553383, 4292991, 2820440, 1898631, 764442, 50811, -245139, -73705, -213931, -455709, -510399, -250858, -126841
		, -251126, -219183, -2284, 111179, -68321, -152994, -18713, 125260, 60045, -56218, -53065, 15953, 37651, 6671, -9922, -6910)
	denominator: tuple[int, ...] = (1, 1, -1, -4, 0, 6, 3, -9, -10, 7, 11, -2, -15, 5, 12, 3, -11, 8, 21, -1, -14, -13, 27, 2, -7, -47, -2
		, 9, 8, -39, -44, 39, 21, 12, -71, 79, 49, 50, -66, 56, 89, 5, -43, -62, 116, -76, -25, -191, 65, -64, 0, -144, -53, 75, 5, 68, -133
		, 253, 26, 181, -164, 237, 124, 71, -138, -63, 200, -149, -52, -337, 180, -223, -1, -296, 75, 1, 0, -1, -75, 296, 1, 223, -180, 337
		, 52, 149, -200, 63, 138, -71, -124, -237, 164, -181, -26, -253, 133, -68, -5, -75, 53, 144, 0, 64, -65, 191, 25, 76, -116, 62, 43, -5
		, -89, -56, 66, -50, -49, -79, 71, -12, -21, -39, 44, 39, -8, -9, 2, 47, 7, -2, -27, 13, 14, 1, -21, -8, 11, -3, -12, -5, 15, 2, -11
		, -7, 10, 9, -3, -6, 0, 4, 1, -1, -1)
	return 2 * crunchCoefficients(x - 2 * 次n, numerator, denominator)

def A005315of9(x: int, 次n: int = 9) -> int:
	"""Return A005315(9) at `x = 18` and A005315(10) at `x = 19`.

	(AI generated docstring)

	With the default offset, these values are 933458 and 8152860.
	For t = `x - 2*次n` >= 0, return 2*[z^t] N(z)/Q(z), where N and Q have the
	stored `numerator` and `denominator` coefficients in ascending order of degree.
	`crunchCoefficients` consumes all coefficients of `numerator` in order, then zeros.

	The identity with the whole counting diagonal D_9(x), `x >= 18`, remains
	conjectural. Exact recurrence evaluation and verified anchor values do not
	constitute an all-input counting proof. The general eventual theorem does
	not identify this particular `numerator` with the counting sequence.

	Parameters
	----------
	x : int
		Row input at the default offset; use `x >= 2*次n`. A negative shifted input
		raises `IndexError` in `crunchCoefficients`.
	次n : int = 9
		Input-origin offset. Changing it translates this fixed formula without
		selecting another coefficient table. The identities above use the default.

	Returns
	-------
	countTotal : int
		Twice the rational-series coefficient at `x - 2*次n`.

	"""
	numerator: tuple[int, ...] = (466729, 4543159, 21484565, 75940876, 222762406, 590962139, 1438573545, 3302338533, 7150294834, 14855441170
		, 29576159509, 57086577567, 106548386997, 194004349946, 343644747613, 596404693036, 1011166623296, 1684939833772, 2751303727007
		, 4425802217379, 6992928107953, 10904749645871, 16733547506752, 25379416276215, 37934488797592, 56107704240866, 81883408565791
		, 118367252519300, 169000885301865, 239203429268799, 334683903811938, 464546069806744, 637857767119017, 869377391619158
		, 1172902064882745, 1571566955158860, 2085472673736438, 2749752728624758, 3592401735828793, 4665194341491333, 6005279885830412
		, 7686815028064698, 9756491282023097, 12317700746218276, 15425419257375590, 19220185935698846, 23761358351098336, 29235474930749945
		, 35698529600246616, 43392699573058349, 52357717201276163, 62901679233076706, 75028707395662399, 89123663708123027
		, 105128158676001691, 123515289399649615, 144128999719013108, 167542969770858240, 193459992251212044, 222568037764815172
		, 254377669532246310, 289706912632340303, 327817125731322750, 369675052956897947, 414232655630947594, 462627817713158139
		, 513443292659636296, 568014959863681471, 624501216015871351, 684467495494919905, 745601990984671137, 809735587545051750
		, 874054257726261714, 940693365000792219, 1006322434202682443, 1073421325362966918, 1138149551362828408, 1203369406195498922
		, 1264758919790296965, 1325594851353846387, 1381124066803120634, 1435059643894804805, 1482287328716564847, 1526963933275619826
		, 1563700131934360103, 1597085716298368897, 1621553339918968987, 1642094191725930121, 1653065131431748849, 1659805208528367791
		, 1656696862236663853, 1649352247070918146, 1632274224943413166, 1611254781339231318, 1581000757448824974, 1547376728268394662
		, 1505362302784389271, 1460779466527552875, 1408932662774587023, 1355485132065881743, 1296101052628554386, 1236174986087184810
		, 1171749522099665354, 1107853553633903503, 1040912525426965938, 975511193108659388, 908450757251644626, 843815809801411879
		, 778767617208895846, 716858972816399976, 655589807641337580, 597973784711250345, 541824883029603835, 489632636911248902
		, 439499208133789723, 393423848497442818, 349771141440085832, 310098224371935635, 273007245780266977, 239670717212823803
		, 208904736853210361, 181559045513067818, 156641355283120478, 134740410364008852, 115034353592256013, 97909005511213037
		, 82692758718387371, 69620277598980622, 58150926784689904, 48412120486703972, 39975826984258096, 32897671138048157
		, 26844869621074888, 21828485945043296, 17594823740427867, 14130177590519151, 11245177626922391, 8914854350982394, 7000996087587062
		, 5475883691637550, 4241020817817575, 3270736850427294, 2496586952014179, 1897170733235635, 1426175534876757, 1067052253192819
		, 789331243625408, 580968600782430, 422502796510357, 305621471031806, 218276652976853, 155005430593372, 108591845982683
		, 75610260084533, 51887592278830, 35372871946926, 23741048906286, 15820244540685, 10365558052157, 6738702005667, 4300936396972
		, 2721606988654, 1687690629820, 1036663169805, 622545275214, 369894190805, 214228117866, 122565878349, 68048740535, 37224445895
		, 19639141495, 10165082221, 5015834348, 2396733572, 1076855745, 458191692, 183771283, 62625282, 29566264, 16287951, 23634788
		, 19458136, 22018636, 19899700, 21355873, 16766898, 10261676, 7578704, 7019294, 7085154, 2024370, 606872, 409825, 1965659, 82451
		, -295806, 280549, 1014503, -11282, -693813, 74942, 731086, 415832, -375567, -277490, 67528, 219158, -3026, -79261, -55477)
	denominator: tuple[int, ...] = (1, 1, 0, -3, 1, 4, 4, -8, -6, 2, 7, -7, -14, 3, 0, -3, -25, 24, 6, 16, -35, 35, 31, 40, -1, 3, 61, -8
		, 57, -93, 84, -119, 68, -215, 18, -151, -6, -161, -170, 67, -146, 201, -360, 511, -186, 641, -337, 722, 41, 575, 42, 165, 504, -377
		, 538, -1103, 862, -1571, 693, -2026, 558, -1650, 200, -1168, -460, 182, -800, 1436, -1518, 2948, -1414, 3672, -1734, 3936, -789, 3013
		, -580, 1291, 893, -976, 1301, -3505, 2467, -5252, 2373, -6343, 2471, -5588, 1572, -3990, 527, -777, -727, 2274, -2114, 5608, -2678
		, 7238, -3485, 7853, -2593, 6360, -2352, 3626, -408, 0, 408, -3626, 2352, -6360, 2593, -7853, 3485, -7238, 2678, -5608, 2114, -2274
		, 727, 777, -527, 3990, -1572, 5588, -2471, 6343, -2373, 5252, -2467, 3505, -1301, 976, -893, -1291, 580, -3013, 789, -3936, 1734
		, -3672, 1414, -2948, 1518, -1436, 800, -182, 460, 1168, -200, 1650, -558, 2026, -693, 1571, -862, 1103, -538, 377, -504, -165, -42
		, -575, -41, -722, 337, -641, 186, -511, 360, -201, 146, -67, 170, 161, 6, 151, -18, 215, -68, 119, -84, 93, -57, 8, -61, -3, 1, -40
		, -31, -35, 35, -16, -6, -24, 25, 3, 0, -3, 14, 7, -7, -2, 6, 8, -4, -4, -1, 3, 0, -1, -1)
	return 2 * crunchCoefficients(x - 2 * 次n, numerator, denominator)

def A005315of10(x: int, 次n: int = 10) -> int:
	"""Return A005315(10) at `x = 20` and A005315(11) at `x = 21`.

	(AI generated docstring)

	With the default offset, these values are 8152860 and 73424650.
	For t = `x - 2*次n` >= 0, return 2*[z^t] N(z)/Q(z), where N and Q have the
	stored `numerator` and `denominator` coefficients in ascending order of degree.
	`crunchCoefficients` consumes all coefficients of `numerator` in order, then zeros.

	The identity with the whole counting diagonal D_10(x), `x >= 20`, remains
	conjectural. Exact recurrence evaluation and verified anchor values do not
	constitute an all-input counting proof. The general eventual theorem does
	not identify this particular `numerator` with the counting sequence.

	Parameters
	----------
	x : int
		Row input at the default offset; use `x >= 2*次n`. A negative shifted input
		raises `IndexError` in `crunchCoefficients`.
	次n : int = 10
		Input-origin offset. Changing it translates this fixed formula without
		selecting another coefficient table. The identities above use the default.

	Returns
	-------
	countTotal : int
		Twice the rational-series coefficient at `x - 2*次n`.

	"""
	numerator: tuple[int, ...] = (4076430, 40788755, 199563993, 733511107, 2254614431, 6301650666, 16205451986, 39323450209, 90074370130
		, 198066802176, 417681946742, 854051926721, 1689473341756, 3260494983770, 6124059026063, 11269907145876
		, 20268708339535, 35825511711476, 62076125988048, 105957865154161, 177717885964657, 294168311593839
		, 479356188657404, 772008026963927, 1225840397037651, 1926038600035945, 2987305853748608
		, 4589277023846426, 6966884292294453, 10484463898718372, 15604891282043390, 23040875926089603
		, 33671804852090960, 48845593081602543, 70176506040640190, 100134327184441148, 141587098521630940
		, 198927163429510838, 277093436706367284, 383680034503060599, 526940082411713565, 719656430077108038
		, 975224367287519252, 1314619240489721221, 1758972812376947938, 2341876600717152270, 3095747564563795866
		, 4073145288174780897, 5322437159305410218, 6924050129583704163, 8948168980022997904
		, 11515262180279155702, 14724334236659583214, 18752166901329949876, 23734405316788360481
		, 29925407068407940798, 37505405712025476888, 46833515285476526436, 58141423481345402954
		, 71927015136040830876, 88477336080282009667, 108470744168836746620, 132247891187321524139
		, 160717743549172978183, 194263523233890148118, 234083975983539253343, 280579955909961544346
		, 335308639569969909657, 398644085376514417333, 472580340347449786755, 557394335773675821599
		, 655605441783481596937, 767290261407682266352, 895592188664244901699, 1040244342300469055201
		, 1205123458324219627733, 1389429430698665037148, 1597892914259516536362, 1828938793481140615748
		, 2088284520543654717942, 2373282641643707516968, 2690784117820113950347, 3036715571085278654765
		, 3419224046872883627660, 3832403227983070794499, 4285877112659156363944, 4771452989181691530614
		, 5300433558757145745660, 5861851323874619524492, 6468912677904870663826, 7107368073135111124658
		, 7792577417453672258167, 8506503220919357964858, 9266933745448588211097, 10051562690330543864019
		, 10880904605953719720028, 11727954374560834111057, 12616269161807349432330, 13513792372615440633462
		, 14447450479850199836286, 15379885403293832756891, 16341718304551775019019, 17290164500235638517935
		, 18259848592805671899605, 19202576376324216358147, 20157249445465906516171, 21070434157297947557907
		, 21985526454226053096300, 22844179452610685261265, 23694422420439226251944, 24473472340304008162029
		, 25234030635926560781519, 25909492656953576498487, 26557151130519660636446, 27107310528946062529636
		, 27621638956310197337025, 28028169523027190805293, 28392585242379344447399, 28641524108961851603591
		, 28844176973921031468939, 28926685251900238223994, 28961100273866919821093, 28873953167716360116286
		, 28739383146182051111919, 28485152689471096799903, 28186614449471468195324, 27773530953511856561942
		, 27321522652074194819724, 26763025228013249417010, 26172946216901670590803, 25486956015485144244306
		, 24778272779827683621503, 23986242731202318545582, 23181462331153099103129, 22307272301461955478096
		, 21430797031828794588306, 20499572192866129387286, 19576514793450301681511, 18613446998013039822331
		, 17668484525821657181608, 16697731746358941810568, 15754068536359681231629, 14797796730801115912740
		, 13876293884487396674008, 12953910386191579884719, 12072422420489778964594, 11200031811285302779511
		, 10372972370257862374746, 9563066703603011370540, 8801206398764009908121, 8062583396899265669164
		, 7373065681499469902298, 6710952738759644271584, 6097499576364823486527, 5513849210496916409672
		, 4977118162767841467918, 4471032678904006831751, 4009081307230585159448, 3577321031103969890702
		, 3186133169027114902832, 2823663399910276964809, 2497694390875550042246, 2198230534363009528895
		, 1930934174054554070358, 1687451437999247023179, 1471759094513666382289, 1276941611672309882914
		, 1105672801322773714145, 952286066314591552636, 818478639308948957195, 699657793373964391091
		, 596814034391108722046, 506268100354766123271, 428519863130732749434, 360658043138740292593
		, 302859178966815591497, 252849561963465554236, 210607244294033946068, 174380718103071087571
		, 144038906643603894612, 118251911276193208916, 96840369443728325244, 78809654694308207482
		, 63970971156745275899, 51592094897869418470, 41497423967596419363, 33156712819930380537
		, 26418798160442961696, 20906226810059668432, 16496010508472903397, 12924212550013792293
		, 10095197233847103540, 7827798854643017424, 6050481321491768488, 4641270429361998784
		, 3548489565081853167, 2691649745200806172, 2034610721143206021, 1525358299913890242, 1139386982713779792
		, 843808489855771730, 622498876011118963, 455130730476344889, 331405788874617009, 239055335900579454
		, 171694861405736510, 122101554785517314, 86434712148567031, 60551742648862673, 42212150388497259
		, 29104351359453912, 19962029199418529, 13532128222797153, 9121996506618857, 6072869945225023
		, 4018609681740450, 2623958819459252, 1702186305332405, 1088475009953091, 691133332802759
		, 432077522423174, 268055412762833, 163513047055618, 98909274696802, 58735671501249, 34560569244005
		, 19925932464655, 11372808216455, 6346910093722, 3502938179788, 1885550198598, 1001910025445
		, 518073775578, 263719988679, 130369670438, 62512200697, 29000257403, 12481916635, 5198737047, 1357409669
		, -84477773, -829400167, -748375868, -792189884, -812069634, -710870986, -492349723, -298537803
		, -376629263, -279934857, -166489040, -8616969, -107063984, -94815175, -40826857, 50479330, -5906341
		, -33380245, -5763607, 32375749, 9697192, -18460735, 490778, 16905110, 8742976, -12389098, -4144729
		, 5694637, 6447943, -3645782, -3630346, -386781, 1822265, -32030, -664191, -466729)
	denominator: tuple[int, ...] = (1, 1, 0, -3, 3, 6, 5, -13, -1, 10, 18, -26, -15, 9, 24, -41, -48, 27, 20, -39, -123, 82, 22, 34, -201
		, 163, 53, 150, -177, 201, 194, 143, 19, -16, 480, -172, 355, -653, 698, -771, 574, -1399, 417, -1090, 234, -1334, -715, -119, -841
		, 478, -2452, 2602, -2000, 3678, -3625, 5605, -1737, 5732, -2562, 5360, 1192, 2986, 1520, -1080, 6166, -5860, 6763, -12063, 9945
		, -15956, 8811, -19669, 7831, -17238, 3777, -13643, -2468, -2081, -7888, 9027, -16891, 25290, -19236, 36342, -25574, 46084, -19678
		, 45334, -18861, 37609, -3140, 18997, 4264, -6609, 24433, -35016, 31694, -63648, 45419, -81343, 43507, -90614, 41150, -78416, 25873
		, -55843, 6731, -12840, -15663, 30463, -41237, 80616, -55673, 113851, -71853, 136062, -64447, 129929, -60616, 104039, -29484, 54695
		, -9357, -6212, 32054, -69246, 51716, -125074, 81368, -157430, 82681, -168693, 84129, -144100, 61280, -101754, 35427, -33033, 0, 33033
		, -35427, 101754, -61280, 144100, -84129, 168693, -82681, 157430, -81368, 125074, -51716, 69246, -32054, 6212, 9357, -54695, 29484
		, -104039, 60616, -129929, 64447, -136062, 71853, -113851, 55673, -80616, 41237, -30463, 15663, 12840, -6731, 55843, -25873, 78416
		, -41150, 90614, -43507, 81343, -45419, 63648, -31694, 35016, -24433, 6609, -4264, -18997, 3140, -37609, 18861, -45334, 19678, -46084
		, 25574, -36342, 19236, -25290, 16891, -9027, 7888, 2081, 2468, 13643, -3777, 17238, -7831, 19669, -8811, 15956, -9945, 12063, -6763
		, 5860, -6166, 1080, -1520, -2986, -1192, -5360, 2562, -5732, 1737, -5605, 3625, -3678, 2000, -2602, 2452, -478, 841, 119, 715, 1334
		, -234, 1090, -417, 1399, -574, 771, -698, 653, -355, 172, -480, 16, -19, -143, -194, -201, 177, -150, -53, -163, 201, -34, -22, -82
		, 123, 39, -20, -27, 48, 41, -24, -9, 15, 26, -18, -10, 1, 13, -5, -6, -3, 3, 0, -1, -1)
	return 2 * crunchCoefficients(x - 2 * 次n, numerator, denominator)

def A005315of11(x: int, 次n: int = 11) -> int:
	"""Return A005315(11) at `x = 22` and A005315(12) at `x = 23`.

	(AI generated docstring)

	With the default offset, these values are 73424650 and 678390116.
	For t = `x - 2*次n` >= 0, return 2*[z^t] N(z)/Q(z), where N and Q have the
	stored `numerator` and `denominator` coefficients in ascending order of degree.
	`crunchCoefficients` consumes all coefficients of `numerator` in order, then zeros.

	The identity with the whole counting diagonal D_11(x), `x >= 22`, remains
	conjectural. Exact recurrence evaluation and verified anchor values do not
	constitute an all-input counting proof. The general eventual theorem does
	not identify this particular `numerator` with the counting sequence.

	Parameters
	----------
	x : int
		Row input at the default offset; use `x >= 2*次n`. A negative shifted input
		raises `IndexError` in `crunchCoefficients`.
	次n : int = 11
		Input-origin offset. Changing it translates this fixed formula without
		selecting another coefficient table. The identities above use the default.

	Returns
	-------
	countTotal : int
		Twice the rational-series coefficient at `x - 2*次n`.

	"""
	numerator: tuple[int, ...] = (36712325, 375907383, 1929414452, 7566598225
		, 24920678269, 74693982045, 205600671062, 533738808678
		, 1307290285246, 3072853850395, 6922726522401, 15115075533707
		, 31914882290602, 65714316045079, 131646302253979, 258288758238174
		, 495136040934932, 932486476049687, 1721284887422228, 3128881743963569
		, 5588141538210805, 9846341132085114, 17078682590548898, 29269025235164241
		, 49454355028402872, 82661562046745451, 136394589585993488, 222860881598938893
		, 359854173006025338, 575883424804502577, 911569301295732538, 1431128269315426818
		, 2224075843787803077, 3430280642865585392, 5240610144765928988, 7950294911219605421
		, 11953906283938900060, 17856520662232448042, 26450362218640442606, 38941605384173380101
		, 56877553535473146825, 82600396180258398112, 119053912242870065399, 170674569630538263193
		, 242924553509585565654, 344010930483405938953, 483829005647471353641, 677222902542373690569
		, 941711687116085284018, 1303572222586547542859, 1793142189837533224361, 2455987768372656623368
		, 3343533636350343833552, 4533248428937288064053, 6110514403693475748342, 8204559921777328027754
		, 10954323600688678375238, 14571469355454201088273, 19277691829361652720427, 25413617428675954079524
		, 33326260858068806883596, 43554533651373384467523, 56631464577342468924092, 73395763234731225817811
		, 94651100608097048223090, 121682148674281550883246, 155678528824807886451043, 198577898865137419100783
		, 252109198532815499591847, 319151626990834621925184, 402172268955641646569479, 505387810262504813399814
		, 632254150087803344734074, 788860510816280873145262, 979957912267528504593172, 1214220407092631004929426
		, 1498055041500364146729480, 1843655199721260471589507, 2259490577906099658261202, 2762482560066622339465823
		, 3363595244509672126265336, 4086019694894849105256101, 4943634267137606602480280, 5967839701621504900079709
		, 7175777576413431383747881, 8609467644535619398043100, 10289505655554830690348298, 12271484754455896612445157
		, 14579366053252254422590041, 17285894651162006417887681, 20417865730865958735988544, 24069460319552166930564126
		, 28269124554794664355579605, 33137546804088885563907962, 38702729100397713545150173, 45117807771037759712054506
		, 52407021006307686955200998, 60762843784628001755348342, 70200842095417757786059857, 80960750209731743370382271
		, 93042555338012060692220382, 106742281097123740633140357, 122034986354875241074004827, 139283203793145554690254527
		, 158424807468717574417613073, 179900331267624031341271989, 203594839793476783752350879, 230039719852061075428626440
		, 259047802576877069326578126, 291255632175451924712806424, 326380214146822090233031008, 365179107309717259252077906
		, 407245460908813746511952917, 453475364146188202359758244, 503305506983682722517469789, 557789791727966553050104481
		, 616171313381286772918005019, 679682941454820436196869811, 747332755183336513290160829, 820555706933176219479220858
		, 898079637156030185322244042, 981566719749888141672155770, 1069416267668868485638979352, 1163544852290974275569139943
		, 1261972900569434437837898090, 1366900539499627309429962474, 1475918128172068451224751215, 1591540340531950941561254572
		, 1710876934363663390655695083, 1836789686764632834167913405, 1965859524339395159250179277, 2101329036672631372182669712
		, 2239206173286189416886130156, 2383148623399987191937143078, 2528553130909525740041573963, 2679526597279043318276197405
		, 2830824052794840305605238189, 2987034615897028185766045544, 3142250499216163588423823741, 3301573828725616770151437554
		, 3458423771990288774611186898, 3618442781524575371184942721, 3774378804888893259894204884, 3932437096868313335925662249
		, 4084709065864982108436761395, 4237978966726621280476104493, 4383709576591105792019366796, 4529272637338181390604431161
		, 4665543330231866414123625095, 4800480304442699024899169006, 4924424723353898280646484763, 5045911299824847803864496283
		, 5154812241186394387183851472, 5260216261302867191188612913, 5351601661998621926835609306, 5438577241971124215144054835
		, 5510310567001776617564599282, 5576884505892321589714792860, 5627245014543321746939199058, 5671891115190145290798613546
		, 5699639879783566418768528820, 5721337334757574244568950774, 5725765549198386700813364966, 5724038320055737390101715948
		, 5704995326992846755821560265, 5679930424856224312844100407, 5637829953893633632420766034, 5590073649275520495461214253
		, 5525877924085714183958029156, 5456610098994270207658585832, 5371792659954511813890646912, 5282680685689911511129031516
		, 5179169906468668422376733105, 5072304507226274783768590610, 4952410782835537821241968386, 4830227257061320985061666324
		, 4696557642197226017744893479, 4561746502479534614138257537, 4417111133128246530042528359, 4272522650887511008607190512
		, 4119837559196354262132620762, 3968384842522301192427608543, 3810575766038070943631925122, 3655140859205756945261035511
		, 3495052363223183848169809493, 3338399456595340899003065914, 3178713164346307388964511886, 3023412383418140019429526608
		, 2866577390975926774727357494, 2714941846880689955083646369, 2563119547082040505376766831, 2417157440514421715555129978
		, 2272182058098372798839843068, 2133564700175379936922838462, 1996919914352064768829735046, 1866965625290505666801780712
		, 1739776787069708998485629605, 1619449813607424407396371612, 1502490505272777968303116101, 1392413406638686012137104165
		, 1286124479196805562347179041, 1186601901734016698211034317, 1091120688031309989447753660, 1002172098162968389275801323
		, 917369244739936867983525956, 838768021940168513446762811, 764289307430317512478405111, 695605602968823285700559019
		, 630916198456155211230864147, 571561120517795782617518789, 515989971572130636605086832, 465258933412471558424315802
		, 418041271916230207670865971, 375154702633975875477479434, 335471093268645347995830987, 299611124694910251448633154
		, 266621880445981325279386708, 236964054145054796212624488, 209838284615857504137541403, 185577739600606268505111893
		, 163516697495137255158134909, 143888677212306664978892546, 126143420621824257667674164, 110438259064452414574833187
		, 96321935789439073131145741, 83894936295859218486240707, 72790213960815127847848724, 63067016160533827895177285
		, 54429327330243875123553755, 46907469466605829796716678, 40264818666641688227860906, 34512250543685570552061132
		, 29462348366500465747391426, 25113644123147088835865147, 21319103404715184459343013, 18070074839697948459137320
		, 15252337408273927367609969, 12853669916830753465564478, 10786241867736298666492495, 9036678013449541467699903
		, 7538148155572900490908829, 6277639009436565897231493, 5204848752167301912943593, 4307989089549192027637450
		, 3549620278371982292709891, 2919587137827706610224492, 2390342732325251236761781, 1953472190012572467092982
		, 1588946661262937781253595, 1290013468665214972763329, 1042286975430238081753000, 840496772053279187560799
		, 674439645849088191023225, 540103292181265214156553, 430344074175974282461588, 342176814033360447806464
		, 270666244171074733653943, 213638883041155512869984, 167731638432108934521825, 131394442445141989327983
		, 102367735083358126724791, 79568036016819600656496, 61499186640090255082939, 47418624554996401318810
		, 36350457688906234747318, 27795601830412899862202, 21127317739737631516593, 16016627291511428800055
		, 12067425015787958066257, 9067052778901481404273, 6769282622895124776329, 5039329660967541326025
		, 3726736255782903531464, 2747764023362127137465, 2012095574557880308497, 1468754130448079581392
		, 1064514324439172265545, 768982239725682208481, 551386741272458113822, 393988731090688019745
		, 279349749184038217410, 197341589143121513926, 138284898713087320616, 96526727197823105643
		, 66809810542321252796, 46052362983509219167, 31463035462622500785, 21402327715460437782
		, 14423022267814586618, 9674864067072317068, 6426046722901254607, 4247224312114580312
		, 2777963304174839387, 1807442277264203084, 1163005006232342068, 744136358393359977
		, 470528624703941171, 295726458358202962, 183526126593171806, 113153631729067750
		, 68822900340750362, 41564429781569213, 24736365314075199, 14608188991005632
		, 8490733853002373, 4893350873129453, 2771751005781139, 1555256393958784
		, 856441100585010, 466600979953723, 249172138462423, 131431274117193
		, 67950816700816, 34626278387272, 17359282851184, 8574794167979
		, 4235242899355, 2081336401825, 1053712044789, 559839427449
		, 318686391409, 212457586956, 125598704536, 104180901256
		, 63292513140, 65794617231, 29698595649, 33765610938
		, 15130320570, 23236785974, 6185268762, 9090877536
		, 3471898237, 7707558245, 1937803610, 1342898006
		, 1551537840, 2464279523, 1456377628, -566497754
		, 888439089, 636138501, 942611193, -705246146
		, 346887147, 67820569, 406455232, -456269691
		, 42861420, -22881810, 140762751, -206137667
		, -51836702, -23437791, 48585729, -52428738
		, -33039105, -16082368, 9989072, -4398672
		, -5782531, -4076430)
	denominator: tuple[int, ...] = (1, 1, 1, -2, 6, 6, 12, -12, 20, 10, 53, -43, 54, -11, 136, -131, 99, -86, 231, -307, 47, -200, 194
		, -460, -347, -145, -274, -189, -1366, 629, -1376, 1155, -2955, 2692, -2629, 3845, -4008, 5539, -2285, 6338, -2000, 6160, 2451, 4145
		, 5839, -1050, 13240, -8498, 19211, -20403, 26473, -32278, 30555, -46553, 30064, -53883, 24162, -57145, 6431, -43256, -16060, -17780
		, -54381, 31335, -89096, 91723, -135113, 167764, -158737, 237427, -179885, 293762, -154199, 309537, -111164, 271063, -6358, 161305
		, 115656, -25977, 285267, -276506, 442144, -573876, 593853, -859777, 676083, -1096136, 677398, -1193366, 557632, -1120730, 302493
		, -801573, -68450, -261687, -554953, 507230, -1055512, 1385486, -1556391, 2288323, -1886611, 3019348, -2052214, 3442860, -1866127
		, 3377159, -1410386, 2740575, -555157, 1497190, 498286, -272814, 1773335, -2373849, 2964173, -4543770, 4004445, -6400589, 4578364
		, -7625825, 4616519, -7842660, 3940681, -6909271, 2584894, -4700777, 632195, -1451716, -1734234, 2574362, -4157943, 6763283, -6382819
		, 10571664, -7912755, 13266791, -8606499, 14365598, -8052540, 13436186, -6423837, 10438041, -3582402, 5565795, -87620, -619179
		, 3899094, -7308157, 7572325, -13567062, 10647268, -18379058, 12389810, -20978012, 12674460, -20732256, 11175126, -17583794, 8132502
		, -11700508, 3788099, -3909509, -1277357, 4881110, -6382842, 13312350, -10889152, 20279232, -14033244, 24607254, -15510972, 25708728
		, -14860006, 23253472, -12382567, 17603643, -8098630, 9462863, -2884611, 0, 2884611, -9462863, 8098630, -17603643, 12382567, -23253472
		, 14860006, -25708728, 15510972, -24607254, 14033244, -20279232, 10889152, -13312350, 6382842, -4881110, 1277357, 3909509, -3788099
		, 11700508, -8132502, 17583794, -11175126, 20732256, -12674460, 20978012, -12389810, 18379058, -10647268, 13567062, -7572325, 7308157
		, -3899094, 619179, 87620, -5565795, 3582402, -10438041, 6423837, -13436186, 8052540, -14365598, 8606499, -13266791, 7912755
		, -10571664, 6382819, -6763283, 4157943, -2574362, 1734234, 1451716, -632195, 4700777, -2584894, 6909271, -3940681, 7842660, -4616519
		, 7625825, -4578364, 6400589, -4004445, 4543770, -2964173, 2373849, -1773335, 272814, -498286, -1497190, 555157, -2740575, 1410386
		, -3377159, 1866127, -3442860, 2052214, -3019348, 1886611, -2288323, 1556391, -1385486, 1055512, -507230, 554953, 261687, 68450
		, 801573, -302493, 1120730, -557632, 1193366, -677398, 1096136, -676083, 859777, -593853, 573876, -442144, 276506, -285267, 25977
		, -115656, -161305, 6358, -271063, 111164, -309537, 154199, -293762, 179885, -237427, 158737, -167764, 135113, -91723, 89096, -31335
		, 54381, 17780, 16060, 43256, -6431, 57145, -24162, 53883, -30064, 46553, -30555, 32278, -26473, 20403, -19211, 8498, -13240, 1050
		, -5839, -4145, -2451, -6160, 2000, -6338, 2285, -5539, 4008, -3845, 2629, -2692, 2955, -1155, 1376, -629, 1366, 189, 274, 145, 347
		, 460, -194, 200, -47, 307, -231, 86, -99, 131, -136, 11, -54, 43, -53, -10, -20, 12, -12, -6, -6, 2, -1, -1, -1)
	return 2 * crunchCoefficients(x - 2 * 次n, numerator, denominator)

boxOfA005315of: list[CallableFunction[[int], int]] = [
	A005315of0, A005315of1, A005315of2, A005315of3, A005315of4, A005315of5
	, A005315of6, A005315of7, A005315of8, A005315of9, A005315of10, A005315of11]
"""Select an existing A005315 formula by its suffix index, from 0 through 11.

(AI generated docstring)

For j = 1, ..., 11, use `boxOfA005315of[j](2*j)` for A005315(j), or
`boxOfA005315of[j](2*j + 1)` for A005315(j + 1). Position zero is the separate
base-case expression. Selection preserves each function's default `次n`.
The diagonal proof status is documented above and in each selected function.
"""

def diagonal1(n: int) -> int:
	"""Return the first A400429 diagonal count for `n` crossings.

	(AI generated docstring)

	The semi-meanders have winding number `n - 2`. The count is `1` at `n = 2`
	and `2` for every `n > 2`.

	Parameters
	----------
	n : int
		Number of crossings, at least `2`. Smaller inputs cause `ZeroDivisionError`.

	Returns
	-------
	countTotal : int
		Number of semi-meanders with `n` crossings and winding number `n - 2`.

	See Also
	--------
	`A005315of1`
		Evaluate the same formula with an optional input-origin offset.
	"""
	return A005315of1(n)

def diagonal2(n: int) -> int:
	"""Return the second A400429 diagonal count for `n` crossings.

	(AI generated docstring)

	The semi-meanders have winding number `n - 4`. The counting identity is proved
	for every `n >= 4`.

	Parameters
	----------
	n : int
		Number of crossings, at least `4`. Smaller inputs evaluate the expression
		outside its counting domain; the domain is not checked.

	Returns
	-------
	countTotal : int
		Number of semi-meanders with `n` crossings and winding number `n - 4`.

	See Also
	--------
	`A005315of2`
		Evaluate the same formula with an optional input-origin offset.
	"""
	return A005315of2(n)

def diagonal3(n: int) -> int:
	"""Return the third A400429 diagonal count for `n` crossings.

	(AI generated docstring)

	The semi-meanders have winding number `n - 6`. The counting identity is proved
	for every `n >= 6`.

	Parameters
	----------
	n : int
		Number of crossings, at least `6`. Smaller inputs cause `IndexError`
		in the coefficient evaluation.

	Returns
	-------
	countTotal : int
		Number of semi-meanders with `n` crossings and winding number `n - 6`.

	See Also
	--------
	`A005315of3`
		Evaluate the rational-series formula with an optional input-origin offset.
	"""
	return A005315of3(n)

def diagonal4(n: int) -> int:
	"""Return the fourth A400429 diagonal count for `n` crossings.

	(AI generated docstring)

	The semi-meanders have winding number `n - 8`. The counting identity is proved
	for every `n >= 8`.

	Parameters
	----------
	n : int
		Number of crossings, at least `8`. Smaller inputs cause `IndexError`
		in the coefficient evaluation.

	Returns
	-------
	countTotal : int
		Number of semi-meanders with `n` crossings and winding number `n - 8`.

	See Also
	--------
	`A005315of4`
		Evaluate the rational-series formula with an optional input-origin offset.
	"""
	return A005315of4(n)

def diagonal5(n: int) -> int:
	"""Evaluate the conjectured fifth A400429 diagonal for `n` crossings.

	(AI generated docstring)

	The result is conjectured to count semi-meanders with winding number `n - 10`
	for every `n >= 10`. Exact formula evaluation does not establish that identity.

	Parameters
	----------
	n : int
		Number of crossings, at least `10`. Smaller inputs cause `IndexError`
		in the coefficient evaluation.

	Returns
	-------
	countTotal : int
		Exact formula value, conjectured to count semi-meanders with `n` crossings
		and winding number `n - 10`.

	See Also
	--------
	`A005315of5`
		Evaluate the rational-series formula with an optional input-origin offset.
	"""
	return A005315of5(n)

def diagonal6(n: int) -> int:
	"""Evaluate the conjectured sixth A400429 diagonal for `n` crossings.

	(AI generated docstring)

	The result is conjectured to count semi-meanders with winding number `n - 12`
	for every `n >= 12`. Exact formula evaluation does not establish that identity.

	Parameters
	----------
	n : int
		Number of crossings, at least `12`. Smaller inputs cause `IndexError`
		in the coefficient evaluation.

	Returns
	-------
	countTotal : int
		Exact formula value, conjectured to count semi-meanders with `n` crossings
		and winding number `n - 12`.

	See Also
	--------
	`A005315of6`
		Evaluate the rational-series formula with an optional input-origin offset.
	"""
	return A005315of6(n)

def diagonal7(n: int) -> int:
	"""Evaluate the conjectured seventh A400429 diagonal for `n` crossings.

	(AI generated docstring)

	The result is conjectured to count semi-meanders with winding number `n - 14`
	for every `n >= 14`. Exact formula evaluation does not establish that identity.

	Parameters
	----------
	n : int
		Number of crossings, at least `14`. Smaller inputs cause `IndexError`
		in the coefficient evaluation.

	Returns
	-------
	countTotal : int
		Exact formula value, conjectured to count semi-meanders with `n` crossings
		and winding number `n - 14`.

	See Also
	--------
	`A005315of7`
		Evaluate the rational-series formula with an optional input-origin offset.
	"""
	return A005315of7(n)

def diagonal8(n: int) -> int:
	"""Evaluate the conjectured eighth A400429 diagonal for `n` crossings.

	(AI generated docstring)

	The result is conjectured to count semi-meanders with winding number `n - 16`
	for every `n >= 16`. Exact formula evaluation does not establish that identity.

	Parameters
	----------
	n : int
		Number of crossings, at least `16`. Smaller inputs cause `IndexError`
		in the coefficient evaluation.

	Returns
	-------
	countTotal : int
		Exact formula value, conjectured to count semi-meanders with `n` crossings
		and winding number `n - 16`.

	See Also
	--------
	`A005315of8`
		Evaluate the rational-series formula with an optional input-origin offset.
	"""
	return A005315of8(n)

def diagonal9(n: int) -> int:
	"""Evaluate the conjectured ninth A400429 diagonal for `n` crossings.

	(AI generated docstring)

	The result is conjectured to count semi-meanders with winding number `n - 18`
	for every `n >= 18`. Exact formula evaluation does not establish that identity.

	Parameters
	----------
	n : int
		Number of crossings, at least `18`. Smaller inputs cause `IndexError`
		in the coefficient evaluation.

	Returns
	-------
	countTotal : int
		Exact formula value, conjectured to count semi-meanders with `n` crossings
		and winding number `n - 18`.

	See Also
	--------
	`A005315of9`
		Evaluate the rational-series formula with an optional input-origin offset.
	"""
	return A005315of9(n)

def diagonal10(n: int) -> int:
	"""Evaluate the conjectured tenth A400429 diagonal for `n` crossings.

	(AI generated docstring)

	The result is conjectured to count semi-meanders with winding number `n - 20`
	for every `n >= 20`. Exact formula evaluation does not establish that identity.

	Parameters
	----------
	n : int
		Number of crossings, at least `20`. Smaller inputs cause `IndexError`
		in the coefficient evaluation.

	Returns
	-------
	countTotal : int
		Exact formula value, conjectured to count semi-meanders with `n` crossings
		and winding number `n - 20`.

	See Also
	--------
	`A005315of10`
		Evaluate the rational-series formula with an optional input-origin offset.
	"""
	return A005315of10(n)

def diagonal11(n: int) -> int:
	"""Evaluate the conjectured eleventh A400429 diagonal for `n` crossings.

	(AI generated docstring)

	The result is conjectured to count semi-meanders with winding number `n - 22`
	for every `n >= 22`. Exact formula evaluation does not establish that identity.

	Parameters
	----------
	n : int
		Number of crossings, at least `22`. Smaller inputs cause `IndexError`
		in the coefficient evaluation.

	Returns
	-------
	countTotal : int
		Exact formula value, conjectured to count semi-meanders with `n` crossings
		and winding number `n - 22`.

	See Also
	--------
	`A005315of11`
		Evaluate the rational-series formula with an optional input-origin offset.
	"""
	return A005315of11(n)

boxOfDiagonals: list[CallableFunction[[int], int]] = [
	diagonal1, diagonal2, diagonal3, diagonal4, diagonal5
	, diagonal6, diagonal7, diagonal8, diagonal9, diagonal10, diagonal11
]
"""Select an A400429 diagonal formula by its zero-based list position.

(AI generated docstring)

For a diagonal number `j` from `1` through `11`, use `boxOfDiagonals[j - 1](n)`
with `n >= 2*j`. The input `n` is the number of crossings, and the winding number
is `n - 2*j`. Position `0` contains `diagonal1`; position `10` contains `diagonal11`.
The separate base-case formula `A005315of0` is not included.

The counting identities for diagonals `1` through `4` are proved throughout their
domains. The counting identities for diagonals `5` through `11` remain conjectural.

See Also
--------
`boxOfA005315of`
	Select the corresponding A005315 formula by suffix, including suffix zero.
"""
