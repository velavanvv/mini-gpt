"""
Character-Level Tokenizer for Mini-GPT
=====================================
Stage 1: Converts human text into discrete integer token IDs and vice versa.
"""

from typing import List, Dict


class CharTokenizer:
    """
    A character-level tokenizer that maps every unique character in the text
    to an integer ID (stoi) and maps integer IDs back to characters (itos).
    """

    def __init__(self, text: str):
        # 1. Extract all unique characters and sort them to ensure deterministic IDs
        self.chars: List[str] = sorted(list(set(text)))
        
        # 2. Vocabulary size is the total count of unique characters
        self.vocab_size: int = len(self.chars)

        # 3. Create mapping: character -> integer token ID
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(self.chars)}

        # 4. Create mapping: integer token ID -> character
        self.itos: Dict[int, str] = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, s: str) -> List[int]:
        """
        Converts a string into a list of integer token IDs.
        Example: "abc" -> [12, 13, 14]
        """
        return [self.stoi[ch] for ch in s]

    def decode(self, token_ids: List[int]) -> str:
        """
        Converts a list of integer token IDs back into readable text.
        Example: [12, 13, 14] -> "abc"
        """
        return "".join([self.itos[i] for i in token_ids])


# ============================================================================
# SELF-TEST & VERIFICATION
# ============================================================================
if __name__ == "__main__":
    import os

    # 1. Load sample dataset
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "input.txt")
    with open(data_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # 2. Build tokenizer
    tokenizer = CharTokenizer(raw_text)

    print("=" * 65)
    print("STAGE 1: CHARACTER-LEVEL TOKENIZER VERIFICATION")
    print("=" * 65)
    print(f"Total dataset characters : {len(raw_text)}")
    print(f"Vocabulary size          : {tokenizer.vocab_size} unique characters")
    print(f"Vocabulary characters    : {''.join(repr(c) + ' ' for c in tokenizer.chars[:15])}... (first 15)")

    # 3. Test encode and decode on a specific sentence
    test_sentence = "I am a hotel"
    encoded_ids = tokenizer.encode(test_sentence)
    decoded_text = tokenizer.decode(encoded_ids)

    print("\n--- Test Encoding & Decoding ---")
    print(f"Original Text : \"{test_sentence}\"")
    print(f"Encoded IDs   : {encoded_ids}")
    print(f"Decoded Text  : \"{decoded_text}\"")

    # 4. Strict assertions
    assert decoded_text == test_sentence, "Decoding failed to reproduce the original sentence!"
    assert len(encoded_ids) == len(test_sentence), "Mismatch between character count and token count!"
    print("\n✅ Verification PASSED: Encoded IDs perfectly reproduce the original text!")

