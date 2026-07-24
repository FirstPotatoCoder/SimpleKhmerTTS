import re

"""
Khmer character-class definitions shared across data generation,
preprocessing, and tokenization.

These lists group Khmer Unicode characters by grammatical role
(consonants, vowels, subscripts, etc.), which the segmentation
regexes in `khmer_ocr.preprocessing.segmentation` are built from.
"""

CONSONANTS = [
    'ក', 'ខ', 'គ', 'ឃ', 'ង', 'ច', 'ឆ', 'ជ', 'ឈ', 'ញ', 'ដ', 'ឋ', 'ឌ', 'ឍ',
    'ណ', 'ត', 'ថ', 'ទ', 'ធ', 'ន', 'ប', 'ផ', 'ព', 'ភ', 'ម', 'យ', 'រ', 'ល',
    'វ', 'ស', 'ហ', 'ឡ', 'អ',
]

SPECIALS = [
    'ឥ', 'ឦ', 'ឧ', 'ឨ', 'ឩ', 'ឪ', 'ឫ', 'ឬ', 'ឭ', 'ឮ', 'ឯ', 'ឰ', 'ឱ', 'ឲ', 'ឳ',
]

SUBSCRIPT = ['្']

POWERSCRIPT = ['៉', '៊', '៌', '៍', '៎', '៏', '័', '៑']

VOWELS = [
    'ា', 'ិ', 'ី', 'ឹ', 'ឺ', 'ុ', 'ូ', 'ួ', 'ើ', 'ឿ', 'ៀ', 'េ', 'ែ', 'ៃ',
    'ោ', 'ៅ', 'ំ', 'ះ', 'ៈ', '់', '៌', '៍', '៎', '៏', '័', '៑', '៓',
]

SIGNS = ['។', '៕', '៖', 'ៗ', '៘', '៙', '៚', '៛', 'ៜ', '៝']

PUNCTUATIONS = [' ', '.', ',', '?', '!', ';', '_', '…', '/', '<', '>', '-']

NUMERALS = [
    '០', '១', '២', '៣', '៤', '៥', '៦', '៧', '៨', '៩',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
]

# Union of every character considered "valid Khmer text" for filtering
# raw corpus text during synthetic sample generation.
KHMER_CHECK = (
    CONSONANTS + SPECIALS + SUBSCRIPT + POWERSCRIPT + VOWELS + SIGNS
    + PUNCTUATIONS + NUMERALS
)


"""
Segment Khmer text into linguistically meaningful "pieces"
(roughly: grapheme clusters — a base consonant plus its optional
subscript(s), diacritics, and vowel) using a set of regex groups
built from the character classes in `charset.py`.

This segmentation is the basis for the model's vocabulary: each
unique piece produced by `sort_pieces` becomes one token.
"""

_POWERSCRIPT_CLASS = ''.join(POWERSCRIPT)
_VOWELS_CLASS = ''.join(VOWELS)

# Group 1: a single consonant/special/sign/numeral/punctuation char,
#          with an optional powerscript diacritic, not followed by a
#          vowel or subscript (i.e. a "bare" character).
GROUP_1 = (
    r'(?<!្)([' + ''.join(CONSONANTS + SPECIALS + SIGNS + NUMERALS + PUNCTUATIONS) + r'])'
    r'(?:[' + _POWERSCRIPT_CLASS + r']?)'
    r'(?![' + _VOWELS_CLASS + r'្])'
)

# Group 2: consonant (+ optional powerscript) + one or two subscript
#          consonants, not followed by a vowel.
GROUP_2 = (
    r'(?<!្)([' + ''.join(CONSONANTS + SPECIALS) + r'](?:[' + _POWERSCRIPT_CLASS + r']?)'
    r'[្][' + ''.join(CONSONANTS) + r'])'
    r'(?:[្][' + ''.join(CONSONANTS) + r'])?'
    r'(?![' + _VOWELS_CLASS + r'្])'
)

# Group 3: consonant (+ optional powerscript) + a vowel (+ optional
#          trailing sign).
GROUP_3 = (
    r'(?<!្)([' + ''.join(CONSONANTS) + r'](?:[' + _POWERSCRIPT_CLASS + r']?)'
    r'[' + _VOWELS_CLASS + r'](?:[ំះំ]?))'
)

# Group 4: consonant (+ optional powerscript) + subscript consonant(s)
#          + a vowel (+ optional trailing sign).
GROUP_4 = (
    r'(?<!្)([' + ''.join(CONSONANTS) + r'](?:[' + _POWERSCRIPT_CLASS + r']?)'
    r'[្][' + ''.join(CONSONANTS) + r']'
    r'(?:[្][' + ''.join(CONSONANTS) + r'])?'
    r'(?:[' + _POWERSCRIPT_CLASS + r']?)'
    r'[' + _VOWELS_CLASS + r'](?:[ំះ]?))'
)

GROUPS = [GROUP_1, GROUP_2, GROUP_3, GROUP_4]


def _extract_matches_with_positions(pattern: str, text: str) -> list[tuple[str, int]]:
    return [(m.group(), m.start()) for m in re.finditer(pattern, text)]


def sort_pieces(text: str) -> list[str]:
    """
    Segment `text` into an ordered list of grapheme-cluster pieces.

    Each regex group is matched independently against the text, and
    matches are placed back into a character-indexed array so the
    final piece order matches their original left-to-right position.
    """
    pieces: list[tuple[str, int]] = []
    for group in GROUPS:
        pieces.extend(_extract_matches_with_positions(group, text))

    slots = ['' for _ in range(len(text))]
    for piece, idx in pieces:
        slots[idx] = piece

    return [piece for piece in slots if piece != '']


def get_len(text: str) -> int:
    return len(sort_pieces(text))


def is_misspelt(text: str) -> bool:
    """
    True if re-joining the segmented pieces does not exactly
    reconstruct the original text (i.e. some character wasn't
    captured by any group — usually a sign of malformed input).
    """
    pieces = sort_pieces(text)
    return ''.join(pieces) != text


def check(text: str) -> tuple[str, str]:
    """Debug helper: print and return (original, reconstructed) text."""
    recon = ''.join(sort_pieces(text))
    print('text:', text)
    print('recon:', recon)
    return text, recon

import re

AUDIO_VOCAB_SIZE = 4096

"""
Tokenizer: converts Khmer text to/from a sequence of integer IDs,
using `segmentation.sort_pieces` to split text into pieces and a
fixed vocabulary (list of unique pieces) to map pieces to IDs.

Special token IDs:
    0 - pad
    1 - bos (beginning of sequence)
    2 - eos (end of sequence)
"""

class Tokenizer:
    def __init__(self, vocab: list[str], max_seq: int = 196, id_offset: int = 0):
        self.unique_pieces = vocab
        self.length = max_seq
        self.id_offset = id_offset

        self.pad_id = 0 + id_offset
        self.bos_id = 1 + id_offset
        self.sep_id = 2 + id_offset
        self.eos_id = 3 + id_offset

        self.token_to_id = {token: idx + id_offset for idx, token in enumerate(vocab)}
        self.id_to_token = {idx + id_offset: token for idx, token in enumerate(vocab)}

    def tokenize(self, text: str, pad: bool = False) -> list[str]:
        tokens = sort_pieces(text)

        if len(tokens) > self.length:
            tokens = tokens[:self.length]

        if pad:
            while len(tokens) < self.length:
                tokens.append('')

        return tokens

    def encode(self, text: str, pad: bool = False) -> list[int]:
        tokens = self.tokenize(text, pad=pad)
        ids = [self.token_to_id[t] for t in tokens if t in self.token_to_id]
        assert len(ids) == len(tokens), (
            f"OOV pieces dropped: {[t for t in tokens if t not in self.token_to_id]} in {text!r}"
        )
        return ids

    def decode(self, token_ids: list[int], skip_special: bool = True) -> str:
        if skip_special:
            token_ids = [idx for idx in token_ids if idx > 3 + self.id_offset]
        return ''.join(
            self.id_to_token[idx] for idx in token_ids if idx in self.id_to_token
        )

    def __len__(self) -> int:
        return len(self.unique_pieces)

    @classmethod
    def from_csv(cls, csv_path: str, max_seq: int = 196, id_offset: int = 0) -> "Tokenizer":
        """Load a vocabulary from a single-row CSV of unique pieces."""
        import csv
        with open(csv_path, 'r', encoding='utf-8') as f:
            vocab = list(csv.reader(f))[0]
        return cls(vocab, max_seq=max_seq, id_offset=id_offset)

    @classmethod
    def from_json(cls, json_path: str, max_seq: int = 196, id_offset: int = 0) -> "Tokenizer":
        """Load a vocabulary from a JSON file of {token: id} pairs."""
        import json
        with open(json_path, 'r', encoding='utf-8') as f:
            vocab_dict = json.load(f)
        vocab = [None] * len(vocab_dict)
        for token, idx in vocab_dict.items():
            vocab[idx] = token
        return cls(vocab, max_seq=max_seq, id_offset=id_offset)


# text_tokenizer = Tokenizer.from_json(
#     "configs/vocab.json",
#     max_seq=196,
#     id_offset=AUDIO_VOCAB_SIZE  # 4096
# )