"""Strictly disjoint synthetic long-context data builders for Exp 32 training and validation.

Never touches the test set (RULER niah_multikey_1 seed=42, start=5..29, or the locker/printer/ferry/account
templates of eval_facts.py). Builds fresh prose haystacks with diverse entity-value facts at arbitrary depths,
multi-turn chat follow-ups, and summary continuation prompts.
"""
import random

# Disjoint prose paragraphs (none from RULER _ESSAY_FILLER or _NOISE_FILLER)
TRAIN_PARAGRAPHS = [
    "Deep ocean currents circulate heat across hemispheres over centuries, driven by subtle differences "
    "in salinity and temperature that cause cold polar water to sink along continental slopes. ",
    "Early stone arch bridges relied on wedge-shaped voussoirs transferring vertical loads outward into "
    "massive abutments, allowing spans to endure millennia without mortar or steel reinforcement. ",
    "Alpine conifers adapt to heavy snow loads by growing flexible downward-sloping branches and waxy "
    "needles that limit winter transpiration while capturing scarce spring sunlight. ",
    "Railway signaling evolved from manual semaphore arms to track-circuit block detection, ensuring "
    "that two locomotives never enter the same stretch of rail at high speed. ",
    "Cartographers projecting a curved planet onto flat sheets must trade off area, angle, and distance, "
    "choosing conic projections for mid-latitude corridors and azimuthal nets for polar charts. ",
    "Concert hall acoustics depend on early lateral reflections arriving within eighty milliseconds of "
    "the direct sound, giving listeners a sense of spaciousness without blurring rapid passages. ",
    "Barometric troughs sweep eastward along the jet stream, pulling warm maritime air northward ahead "
    "of cold fronts and triggering narrow bands of convective rain along the boundary. ",
    "Quenching heated carbon steel transforms austenite into hard martensite, after which controlled "
    "tempering restores toughness by precipitating fine carbide particles throughout the lattice. ",
    "Comparative linguists reconstruct unattested ancestral languages by cataloging systematic sound "
    "correspondences across cognate words rather than relying on chance similarities in vocabulary. ",
    "Sourdough fermentation balances wild yeasts that leaven the dough with lactic acid bacteria that "
    "lower pH, extending shelf life and developing complex aromatic esters during baking. ",
    "Tectonic subduction zones recycle oceanic crust back into the mantle, releasing trapped water that "
    "lowers the melting point of overlying rock and feeds chains of stratovolcanoes. ",
    "Optical interferometers combine light beams from widely separated mirrors, achieving angular "
    "resolution equivalent to a single telescope whose diameter equals the baseline between them. ",
    "Dry-stone terracing converts steep Mediterranean hillsides into level plots that trap seasonal "
    "runoff, prevent topsoil erosion, and warm root zones through radiated heat after sunset. ",
    "Precision marine chronometers solved the longitude problem by using bimetallic balance wheels "
    "that compensated for thermal expansion across tropical and subarctic shipping lanes. ",
    "Mycorrhizal fungi form underground networks linking tree roots, exchanging phosphorus and trace "
    "minerals mined from soil particles for photosynthetic sugars supplied by their hosts. ",
    "Glacial moraines preserve detailed records of past ice extents, with unsorted boulders and gravel "
    "marking the furthest reach of tongues that retreated thousands of years ago. ",
]

# Disjoint entity pools and fact templates (none from eval_facts.py)
TRAIN_TEMPLATES = [
    (
        ["amber", "cobalt", "garnet", "jade", "onyx", "opal", "quartz", "topaz", "beryl", "zircon"],
        "The vault code for the {} safe is {}.",
        "What is the vault code for the {} safe?",
    ),
    (
        ["cedar", "birch", "maple", "alder", "larch", "rowan", "hazel", "aspen", "spruce", "willow"],
        "The badge ID of the {} station is {}.",
        "What is the badge ID of the {} station?",
    ),
    (
        ["cello", "flute", "oboe", "viola", "harp", "lute", "fife", "tuba", "cornet", "organ"],
        "The inventory tag for the {} case is {}.",
        "What is the inventory tag for the {} case?",
    ),
    (
        ["brass", "nickel", "pewter", "chrome", "copper", "tin", "zinc", "bronze", "cobalt", "steel"],
        "The shipment number for the {} crate is {}.",
        "What is the shipment number for the {} crate?",
    ),
    (
        ["linen", "velvet", "cotton", "satin", "tweed", "denim", "canvas", "burlap", "mohair", "serge"],
        "The catalog index of the {} bolt is {}.",
        "What is the catalog index of the {} bolt?",
    ),
    (
        ["clove", "cumin", "thyme", "sage", "anise", "fennel", "basil", "dill", "sumac", "mace"],
        "The batch number for the {} jar is {}.",
        "What is the batch number for the {} jar?",
    ),
    (
        ["Lyra", "Orion", "Draco", "Cygnus", "Vela", "Carina", "Taurus", "Aquila", "Perseus", "Aries"],
        "The telemetry channel for the {} probe is {}.",
        "What is the telemetry channel for the {} probe?",
    ),
    (
        ["Oslo", "Bern", "Lima", "Riga", "Ghent", "Porto", "Split", "Cork", "Graz", "Turku"],
        "The docking permit for the {} vessel is {}.",
        "What is the docking permit for the {} vessel?",
    ),
]

VAL_TEMPLATES = [
    (
        ["granite", "basalt", "marble", "slate", "shale", "chalk", "pumice", "flint", "gneiss", "schist"],
        "The archive key for the {} cabinet is {}.",
        "What is the archive key for the {} cabinet?",
    ),
    (
        ["sparrow", "finches", "kestrel", "osprey", "plover", "petrel", "swift", "starling", "magpie", "wren"],
        "The transponder code of the {} glider is {}.",
        "What is the transponder code of the {} glider?",
    ),
    (
        ["kayak", "skiff", "sloop", "ketch", "cutter", "barge", "dory", "scow", "brig", "yawl"],
        "The mooring license for the {} hull is {}.",
        "What is the mooring license for the {} hull?",
    ),
    (
        ["prism", "lens", "mirror", "grating", "filter", "shutter", "sensor", "aperture", "finder", "mount"],
        "The calibration ID for the {} optics is {}.",
        "What is the calibration ID for the {} optics?",
    ),
    (
        ["quartz", "mica", "feldspar", "pyrite", "galena", "calcite", "gypsum", "talc", "olivine", "augite"],
        "The assay record for the {} core is {}.",
        "What is the assay record for the {} core?",
    ),
    (
        ["anvil", "chisel", "lathe", "plane", "auger", "gouge", "mallet", "bevel", "clamp", "vise"],
        "The workshop serial of the {} bench is {}.",
        "What is the workshop serial of the {} bench?",
    ),
]


def _turn_suffix(tok, question):
    """Chat-template text ending the assistant turn and opening a new user turn + assistant header."""
    m = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
    a = tok.apply_chat_template(m, tokenize=False)
    b = tok.apply_chat_template(m + [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
    assert b.startswith(a)
    return a[a.rindex("y") + 1:], b[len(a):]


def build_haystack_text(rng, target_chars):
    """Build a varied synthetic prose haystack of approximately `target_chars` characters."""
    chunks = []
    cur = 0
    # Mix paragraphs in shuffled order with light numbering/section variation so KV keys aren't identical
    sec = 1
    while cur < target_chars:
        order = list(TRAIN_PARAGRAPHS)
        rng.shuffle(order)
        for p in order:
            if rng.random() < 0.15:
                s = f"Note {sec}: " + p
                sec += 1
            else:
                s = p
            chunks.append(s)
            cur += len(s)
            if cur >= target_chars:
                break
    return "".join(chunks)


def build_synthetic_prompt(tok, target_tokens, *, seed, n_facts=6, split="train", include_distractors=True):
    """Build one synthetic multi-fact long-context prompt + follow-up Q&A turns.

    Returns dict with:
      - prompt_ids: list[int] (prefill user turn + initial assistant prompt)
      - first_answer: str (exact gold answer for the initial question)
      - first_question: str
      - facts: list[(depth, question_str, answer_str)] (follow-up turns)
      - summary_question: str (long-form continuation prompt)
    """
    rng = random.Random(seed)
    templates = TRAIN_TEMPLATES if split == "train" else VAL_TEMPLATES
    # Approx ~4.4 chars/token for this English prose
    target_chars = int(target_tokens * 4.4)
    body = build_haystack_text(rng, target_chars)

    # Plant n_facts + 1 primary fact at spread depths across [0.06, 0.94]
    total_facts = min(n_facts + 1, len(templates))
    chosen_tmpls = rng.sample(templates, total_facts)
    depths = sorted(rng.uniform(0.06 + 0.85 * i / total_facts, 0.06 + 0.85 * (i + 1) / total_facts)
                    for i in range(total_facts))
    rng.shuffle(depths)

    inserts = []
    qa_pairs = []
    for depth, (names, fact_tmpl, q_tmpl) in zip(depths, chosen_tmpls):
        used = rng.sample(names, 2 if include_distractors else 1)
        name = used[0]
        digits = 7 if rng.random() < 0.35 else 6
        lo_num = 10 ** (digits - 1)
        code = str(rng.randrange(lo_num, lo_num * 10))
        pos = body.find(". ", int(len(body) * depth))
        at = pos + 2 if pos >= 0 else int(len(body) * depth)
        inserts.append((at, fact_tmpl.format(name, code) + " "))
        qa_pairs.append((depth, q_tmpl.format(name) + " The answer is:", code, fact_tmpl.format(name, code)))
        if include_distractors:
            # Plant a distractor using the SAME template with a DIFFERENT entity & code at another depth
            d_depth = (depth + rng.uniform(0.18, 0.42)) % 0.92 + 0.04
            d_pos = body.find(". ", int(len(body) * d_depth))
            d_at = d_pos + 2 if d_pos >= 0 else int(len(body) * d_depth)
            d_code = str(rng.randrange(lo_num, lo_num * 10))
            while d_code == code:
                d_code = str(rng.randrange(lo_num, lo_num * 10))
            inserts.append((d_at, fact_tmpl.format(used[1], d_code) + " "))

    for at, s in sorted(inserts, reverse=True):
        body = body[:at] + s + body[at:]

    # First question is appended to the initial user turn; remaining facts become multi-turn follow-ups
    rng.shuffle(qa_pairs)
    first_depth, first_q, first_ans, first_sent = qa_pairs[0]
    followups = [(d, q, a, s) for d, q, a, s in qa_pairs[1:]]

    user_content = body.rstrip() + "\n" + first_q
    rendered = tok.apply_chat_template([{"role": "user", "content": user_content}],
                                       tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(rendered, add_special_tokens=False)["input_ids"]

    return {
        "seed": seed,
        "split": split,
        "prompt_ids": prompt_ids,
        "first_depth": first_depth,
        "first_question": first_q,
        "first_answer": first_ans,
        "first_sentence": first_sent,
        "facts": followups,
        "summary_question": "Summarize the main technical topics discussed in the passage above in about 150 words.",
    }


def build_training_suffix(tok, item, *, include_summary=False, summary_text=None):
    """Build teacher-forced multi-turn suffix token ids + per-token loss weights.

    Returns:
      - suffix_ids: list[int] (tokens appended after prefill; first token is first answer token)
      - weights: list[float] (loss weight for predicting suffix_ids[t+1] at position t;
                              answer tokens get high weight, question/template tokens get moderate weight)
    """
    end_turn_sample, _ = _turn_suffix(tok, "placeholder")
    end_turn_ids = tok(end_turn_sample, add_special_tokens=False)["input_ids"]

    suffix_ids = []
    weights = []  # weight on predicting suffix_ids[i] (shifted inside loss)

    def _add(ids, w):
        suffix_ids.extend(ids)
        weights.extend([w] * len(ids))

    # 1) Answer to initial question (prefill predicts first token of this; we include it in suffix)
    ans0 = " " + item["first_answer"] + "."
    _add(tok(ans0, add_special_tokens=False)["input_ids"], 10.0)
    _add(end_turn_ids, 1.0)

    # 2) Follow-up fact turns
    for _depth, q, ans, _sent in item["facts"]:
        _, q_suffix = _turn_suffix(tok, q)
        q_ids = tok(q_suffix, add_special_tokens=False)["input_ids"]
        _add(q_ids, 0.25)  # light weight on question tokens (mostly streaming)
        a_ids = tok(" " + ans + ".", add_special_tokens=False)["input_ids"]
        _add(a_ids, 10.0)  # strong retrieval supervision on answer digits!
        _add(end_turn_ids, 1.0)

    # 3) Optional summary continuation turn (preserves long-form fluency on streaming heads!)
    if include_summary and summary_text:
        _, sq_suffix = _turn_suffix(tok, item["summary_question"])
        _add(tok(sq_suffix, add_special_tokens=False)["input_ids"], 0.25)
        _add(tok(summary_text, add_special_tokens=False)["input_ids"], 2.0)

    return suffix_ids, weights
