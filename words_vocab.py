"""Words used to make practice words for the word-reading AI.
Written in Cyrillic; the Latin forms are made automatically.
Plus random letter strings, so the AI learns to read ANY word, not only these."""
import random
from converter import to_new_latin

CYR_WORDS = """
Тошкент Самарқанд Бухоро Хива Фарғона Андижон Наманган Қарши Термиз Нукус Ўзбекистон Жиззах Навоий Гулистон
шаҳар қишлоқ уй мактаб университет китоб дафтар қалам ўқитувчи ўқувчи талаба она ота ака ука опа сингил бола қиз
ўғил дўст одам ҳаёт вақт кун тун эрталаб кечқурун бугун эртага кеча йил ой ҳафта соат дақиқа сув нон чой гўшт ош
палов мева олма узум анор қовун тарвуз сабзи пиёз туз шакар сут қатиқ ёғ тухум гул дарахт ер осмон қуёш юлдуз ёмғир
қор шамол тоғ дарё денгиз кўл йўл кўча бозор дўкон пул иш ишчи шифокор касал касалхона дори бош кўз қўл оёқ юрак тил
сўз гап хат ҳарф алифбо лотин кирилл янги эски катта кичик яхши ёмон чиройли оқ қора қизил яшил сариқ кўк бир икки уч
тўрт беш олти етти саккиз тўққиз ўн юз минг келди кетди борди ўқиди ёзди айтди кўрди билди қилди берди олди ишлади
яшайди севаман раҳмат салом хайр ҳа йўқ мен сен биз сиз улар нима қаерда қачон нега қандай ким ғишт ғалаба ғоз ғўза
ҳаво ҳайвон ҳисоб ҳукумат қонун давлат мамлакат республика президент вазир оила болалар мусиқа ашула рақс тарих
маданият адабиёт шеър ёзувчи шоир Бобур Улуғбек Темур олим фан тиббиёт математика физика кимё биология информатика
компьютер телефон интернет дастур маълумот таълим имтиҳон баҳо савол жавоб вазифа лойиҳа жамоа ғолиб мусобақа футбол
спорт соғлиқ бахт муҳаббат тинчлик эркинлик мустақиллик байрам Наврўз тўй меҳмон дастурхон қўшни маҳалла кўприк бино
хона дераза эшик стол стул автобус машина поезд самолёт метро бекат вокзал Европа Осиё Америка Россия Қозоғистон
Тожикистон Қирғизистон цирк станция объект маъно санъат жамият иқтисод банк сўм ёшлар қўшиқ чироқ чўл чақалоқ шовқин
шошилинч шифо шахмат чарм чиқиш чумоли ғазал ғамхўр ғурур ҳовли ҳикоя ҳунар қуш қум қайиқ қалб ўрмон ўйин ўрик ўтин
юзлаб юриш ёқимли ёрдам ёз ёшлик қовоқ хонадон хурмо хизмат хабар тушлик кийим кўйлак этик шим дўппи чопон атлас
""".split()

LAT_CHARS = list("abcdefghijklmnopqrstuvxyz") + ["ö", "ğ", "ş", "ç"]
CYR_CHARS = list("абвгдеёжзийклмнопрстуфхцчшъьэюяўқғҳ")


def forms(cyr_word):
    """One Cyrillic word -> its three written forms, as (script_style, text_to_draw, label).
    label = what the AI must output (lowercase; oʻ and ö are the same letter, gʻ and ğ too)."""
    new = to_new_latin(cyr_word)
    old = new.replace("ş", "sh").replace("ç", "ch").replace("Ş", "Sh").replace("Ç", "Ch")
    out = [("cyr", cyr_word, cyr_word.lower())]
    if "ʼ" not in new:                     # no pictures of the tutuq sign in our data
        out.append(("old", old, old.lower()))
        out.append(("new", new, new.lower()))
    return out


def random_word(rng):
    style = rng.choice(["cyr", "old", "new"])
    n = rng.randint(2, 9)
    if style == "cyr":
        chars = [c for c in CYR_CHARS if c not in "ъь"]
        w = "".join(rng.choice(chars) for _ in range(n))
    else:
        chars = LAT_CHARS if style == "new" else [c for c in LAT_CHARS if c not in "şç"]
        w = "".join(rng.choice(chars) for _ in range(n))
    return style, w, w


def sample(rng, p_random=0.4):
    if rng.random() < p_random:
        return random_word(rng)
    return rng.choice(forms(rng.choice(CYR_WORDS)))


def lexicon(exclude=()):
    """All dictionary words in the AI's spelling (Cyrillic, old Latin with sh/ch, new Latin)."""
    words = set()
    for w in CYR_WORDS:
        for _, _, label in forms(w):
            if label not in exclude:
                words.add(label)
    return sorted(words)


# letter pairs that differ only by a small mark (or look the same) -> half a mistake
_NEAR = {frozenset(p) for p in ["gğ", "oö", "sş", "cç", "uў", "кқ", "гғ", "хҳ", "eё", "ий", "ou", "ğg"]}


def _dist(a, b):
    d = [float(j) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], float(i)
        for j, cb in enumerate(b, 1):
            sub = 0.0 if ca == cb else (0.5 if frozenset((ca, cb)) in _NEAR else 1.0)
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + sub)
    return d[-1]


def correct(word, words):
    """Replace a read word by the closest dictionary word if it is close enough
    (at most ~1 wrong letter in 3); otherwise keep what the AI read."""
    w = word.lower()
    if not w or w in words:
        return word
    best, bd = None, 99
    for cand in words:
        if abs(len(cand) - len(w)) > 3:
            continue
        d = _dist(w, cand)
        if d < bd:
            best, bd = cand, d
    return best if best is not None and bd <= max(1.0, 0.4 * len(w)) else word
