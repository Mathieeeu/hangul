"""
Outils hangul pour décomposer/recomposer une syllabe et la romaniser

une syllabe coréenne = initiale (19 choix) + voyelle (21) + finale (optionnel, 28 dont la null)
Unicode range les 11172 syllabes à partir de U+AC00 (가)
"""

N_CHO, N_JUNG, N_JONG = 19, 21, 28
N_SYLLABLES = N_CHO * N_JUNG * N_JONG  # 11172
BASE = 0xAC00  # "가"

# Jamo de compatibilité (dans l'ordre unicode)
CHO = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
JUNG = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
JONG = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")

# romanisation des jamo
ROM_CHO = ["g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"]
ROM_JUNG = ["a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo", "we", "wi",
            "yu", "eu", "ui", "i"]
# en finale, bcp de consonnes se prononcent pareil (ㅅ, ㅈ, ㅊ, ㅌ, ㅎ -> "t")
ROM_JONG = ["", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "l", "l", "l", "p", "l", "m", "p", "p", "t", "t",
            "ng", "t", "t", "k", "t", "p", "t"]


def compose(cho: int, jung: int, jong: int) -> str:
    """(indices) -> syllabe.  compose(18, 0, 4) == '한'"""
    return chr(BASE + (cho * N_JUNG + jung) * N_JONG + jong)


def decompose(syllable: str) -> tuple[int, int, int]:
    """syllabe -> (indices).  decompose('한') == (18, 0, 4)"""
    s = ord(syllable) - BASE
    return s // (N_JUNG * N_JONG), (s % (N_JUNG * N_JONG)) // N_JONG, s % N_JONG


def jamo(syllable: str) -> list[str]:
    """'한' -> ['ㅎ', 'ㅏ', 'ㄴ']  (sans finale vide)"""
    c, v, f = decompose(syllable)
    return [CHO[c], JUNG[v]] + ([JONG[f]] if f else [])


def romanize(syllable: str) -> str:
    """'한' -> 'han'  (romanisation d'une syllabe isolée)"""
    c, v, f = decompose(syllable)
    return ROM_CHO[c] + ROM_JUNG[v] + ROM_JONG[f]

def common_mask() -> list[bool]:
    """
    Les 2350 syllabes "courantes" sont celles du standard KS X 1001, c'est-à-dire exactement celles encodables en EUC-KR. Ce sont aussi les 2350 classes du jeu de données d'entrainement.
    Renvoie une liste de 11172 booléens (true = syllabe courante).
    """
    return [len(chr(BASE + i).encode("euc-kr")) == 2 for i in range(N_SYLLABLES)]


if __name__ == "__main__":
    for s in "한국어":
        print(s, decompose(s), jamo(s), romanize(s))
    print("syllabes courantes :", sum(common_mask()))
