from typing import Self, TypeVar

from vdaf_poc.field import NttField

F = TypeVar("F", bound=NttField)


def encode_into_bit_vec(field: type[F], val: int, bits: int) -> list[F]:
    """
    Encode the bit representation of `val` with at most `bits` number of bits,
    as a vector of field elements (least significant bit first).

    Pre-conditions:

        - `val >= 0`
        - `bits >= 0`
    """
    if val >= 2 ** bits:
        # Sanity check we are able to represent `val` with `bits` bits.
        raise ValueError("Number of bits is not enough to represent "
                         "the input integer.")
    return [field((val >> l) & 1) for l in range(bits)]


def decode_from_bit_vec(field: type[F], vec: list[F]) -> F:
    """
    Decode the field element from the bit representation, expressed as a
    vector of field elements `vec`.

    This may also be used with secret shares of a bit representation, since it
    is linear.
    """
    bits = len(vec)
    if field.MODULUS >> bits == 0:
        raise ValueError("Number of bits is too large to be "
                         "represented by field modulus.")
    decoded = field(0)
    for (l, bit) in enumerate(vec):
        decoded += field(1 << l) * bit
    return decoded


class Field32(NttField):
    """The finite field GF(4293918721)."""

    MODULUS = 4293918721
    GEN_ORDER = 2**20
    ENCODED_SIZE = 4

    @classmethod
    def gen(cls):
        return cls(3925978153)


class Field40(NttField):
    """
    The finite field GF(2^20 * 1048555 + 1).
    Modulus is selected using https://github.com/cfrg/draft-irtf-cfrg-vdaf/blob/main/misc/prime-hunt.md
    first one by running `search(20, 40, 200)`
    q = 5 * 43 * 4877 = 1048555
    p = 2^20 * q + 1
    generator = pow(7, q, p)
    """

    MODULUS = 2**20 * 1048555 + 1
    GEN_ORDER = 2**20
    ENCODED_SIZE = 5

    @classmethod
    def gen(cls) -> Self:
        return cls(7) ** 1048555
