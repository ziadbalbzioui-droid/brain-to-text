"""Label vocabulary, as defined on the competition's data page. Index 0 is the CTC blank."""

PHONEMES = (
    ["<blank>"]
    + "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K".split()
    + "L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split()
    + ["|"]  # silence between words
)
BLANK = 0
SILENCE = len(PHONEMES) - 1
N_CLASSES = len(PHONEMES)
