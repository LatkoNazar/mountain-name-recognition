import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
from train_encoder import (
    OUT,
    AutoTokenizer,
    AutoModelForTokenClassification,
    encode,
    DEVICE,
)
from encoder_demo import recognize_batch

if not (OUT / "model.safetensors").exists():
    OUT = OUT.with_name("ettin-voice-17")

pytestmark = pytest.mark.skipif(
    not (OUT / "model.safetensors").exists(), reason="Local weights required"
)


def test_encoding():
    tok = AutoTokenizer.from_pretrained(OUT, add_prefix_space=True)
    _, tags = encode(
        tok,
        [
            (
                ["We", "climbed", "Mont", "Blanc", "."],
                ["O", "O", "B-MOUNTAIN", "I-MOUNTAIN", "O"],
            )
        ],
    )[0]
    assert tags == [-100, 0, 0, 1, 2, -100, 0, -100]


def test_batch():
    tok = AutoTokenizer.from_pretrained(OUT, add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(
        OUT, reference_compile=False, attn_implementation="sdpa"
    ).to(DEVICE)
    texts = ["We climbed Mont Blanc.", "", "We saw Mount Everest from a distance."]
    out = recognize_batch(texts, model, tok, 3)
    assert out == recognize_batch(texts, model, tok, 1)
    assert out[0] == [dict(text="Mont Blanc", start=11, end=21, label="MOUNTAIN")]
    assert out[1] == []
    assert out[2][0]["text"] == "Mount Everest"
