# PINE VDAF Reference Implementation

This directory contains the reference implementation of PINE VDAF.

## Installation

As a dependency of another project, from git (`<ref>` is a branch, tag or
commit):

```
python -m pip install "vdaf_pine_poc @ git+https://github.com/junyechen1996/draft-chen-cfrg-vdaf-pine@<ref>#subdirectory=poc"
```

For development, from this directory:

```
python -m pip install -e .
python -m pip install mypy   # only needed for type checking
```

## Usage

```python
from vdaf_poc.common import gen_rand
from vdaf_poc.vdaf import run_vdaf
from vdaf_pine_poc import Pine64, encode_float

num_frac_bits = 4
pine = Pine64(
    l2_norm_bound=encode_float(1.0, num_frac_bits),
    num_frac_bits=num_frac_bits,
    dimension=20,
    chunk_length=150,
    chunk_length_norm_equality=4,
    num_shares=2,
)
measurements = [[0.0] * 20, [0.0] * 20]
measurements[0][0] = 1.0
measurements[1][1] = 1.0

agg_result = run_vdaf(
    pine, gen_rand(pine.VERIFY_KEY_SIZE), None, b"my application", measurements
)
```

Available instantiations: `Pine128`, `Pine64`, `Pine64HmacSha256Aes128`,
`Pine32HmacSha256Aes128` and `Pine40HmacSha256Aes128`. `Pine` can be used
directly to pick the field, XOF and number of proofs.

## Run unit tests

```
python -m unittest
```

## Type checking

```
python -m mypy vdaf_pine_poc/*.py *.py tests/*.py
```

## Generating test vectors

```
python gen_test_vec.py
```

Vectors are written to `test_vec/<draft version>/`, or to `TEST_VECTOR_PATH`
if set.
