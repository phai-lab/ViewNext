"""Scene captions: write one from the context images, and encode it with H3's text encoder.

The released models were trained with a caption on every step: a ~300-word description of the scene written by
``google/gemma-4-E4B-it`` (greedy decoding) from the scene's images, encoded by the frozen MiniMax-H3 text encoder
(``Ref2VA/text_encoder`` + ``Ref2VA/processor``) into a [tokens, 5120] embedding. At inference, caption only the
context images. Without a caption (a blank prompt) unseen regions, such as the back of an object, tend to come out as
flat white planes.

The text encoder (about 66 GB in BF16) and the DiT (62 GB) are not loaded together: ``encode`` runs first and frees
the GPU before the generator loads.
"""

import gc
import re
from pathlib import Path

# The training captioner's instruction (examples/minimax_h3/nvs/caption.py, 300 words: 250-350).
INSTRUCTION = (
    "These views show the same scene. Write a detailed English scene description of approximately "
    "{target_words} words, between {min_words} and {max_words} words. "
    "Describe the visible setting, main objects, their spatial arrangement, shapes, materials, "
    "textures, colors, surfaces, background and lighting. Combine the visible details into one "
    "coherent description that applies across these views, in three similarly sized paragraphs. "
    "Use concrete, non-repetitive language. "
    "Include only clearly visible facts; do not infer locations, brands, identities or hidden objects. "
    "Do not invent details or speculate about uses, atmosphere, history or events to fill the word count. "
    "Do not transcribe signs or name places. Do not describe camera movement, image layout or say "
    "'the images show'. Return only the English description in complete sentences, with no title, "
    "bullet points, preamble, word count or reasoning."
)
WORDS = dict(target_words=300, min_words=250, max_words=350)
CAPTIONER = "google/gemma-4-E4B-it"


def word_count(text):
    return len(re.findall(r"\b[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*\b", text))


def caption_problem(text):
    count = word_count(text)
    if not WORDS["min_words"] <= count <= WORDS["max_words"]:
        return f"Caption has {count} words; expected {WORDS['min_words']} to {WORDS['max_words']}"
    if not text.rstrip().endswith((".", "!", "?", '."', '!"', '?"')):
        return "Caption does not end with a complete sentence"
    return None


def revision_instruction(draft):
    count = word_count(draft)
    difference = WORDS["target_words"] - count
    adjustment = (f"Add approximately {difference} words of non-redundant visible detail. " if difference > 0 else
                  f"Remove approximately {-difference} words of redundant phrasing. ")
    return (f"Validation result: {caption_problem(draft) or 'valid'}. This draft has {count} words. "
            f"Revise it to approximately {WORDS['target_words']} words, between "
            f"{WORDS['min_words']} and {WORDS['max_words']}. {adjustment}"
            "Write exclusively in English. Remove all quoted or transcribed writing, product names, slogans and "
            "translations of labels. Describe only their visible colors, shapes and placement instead. "
            "Use the original images to check the draft's facts; remove unsupported details. "
            "Do not invent or repeat facts to reach the word count. End with a complete sentence. "
            "Return only the revised English scene description, without reasoning or commentary.")


def write_caption(images, model=CAPTIONER, attempts=3, max_new_tokens=768, device="cuda"):
    """A training-style caption of the context ``images`` (PIL, any size; resized to 384 px as in training)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(model)
    captioner = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16, device_map=device).eval()
    views = []
    for image in images:
        w, h = image.size
        scale = 384 / min(w, h)
        views.append(image.convert("RGB").resize((max(1, round(w * scale)), max(1, round(h * scale)))))
    conversation = [dict(role="user", content=[*[dict(type="image", image=v) for v in views],
                                               dict(type="text", text=INSTRUCTION.format(**WORDS))])]
    caption = ""
    for attempt in range(attempts):
        turns = conversation if not attempt else conversation + [
            dict(role="assistant", content=[dict(type="text", text=caption)]),
            dict(role="user", content=[dict(type="text", text=revision_instruction(caption))])]
        inputs = processor.apply_chat_template([turns], tokenize=True, add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt", padding=True, enable_thinking=False)
        inputs = inputs.to(device, dtype=captioner.dtype)
        with torch.inference_mode():
            output = captioner.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        caption = " ".join(processor.batch_decode(output[:, inputs.input_ids.shape[1]:],
                                                  skip_special_tokens=True)[0].strip().strip('"').split())
        if caption_problem(caption) is None:
            break
    problem = caption_problem(caption)
    if problem:
        print(f"WARNING caption kept after {attempts} attempts: {problem}", flush=True)
    del captioner
    _free()
    return caption


def text_encoder_files(root):
    """The encoder shards and processor folder of an H3 ``Ref2VA`` download (``ROOT/text_encoder``, ``ROOT/processor``)."""
    root = Path(root)
    shards = sorted((root / "text_encoder").glob("model-*.safetensors"))
    processor = root / "processor"
    if not shards or not processor.is_dir():
        raise FileNotFoundError(f"{root}: expected text_encoder/model-*.safetensors and processor/ "
                                "(hf download MiniMaxAI/MiniMax-H3 --include 'Ref2VA/text_encoder/*' 'Ref2VA/processor/*')")
    return shards, processor


def encode(captions, text_encoder_root, device="cuda"):
    """[tokens, 5120] BF16 CPU embeddings of each caption, exactly as the training captions were encoded."""
    import os
    os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")   # local files only
    import torch
    from diffsynth.core import ModelConfig
    from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, MiniMaxH3Unit_PromptEmbedder
    shards, processor = text_encoder_files(text_encoder_root)
    pipe = MiniMaxH3Pipeline.from_pretrained(device=device, torch_dtype=torch.bfloat16,
                                             model_configs=[ModelConfig(path=[str(p) for p in shards])],
                                             processor_config=ModelConfig(path=str(processor)))
    pipe.text_encoder.eval()
    embedder = MiniMaxH3Unit_PromptEmbedder()
    out = []
    for caption in captions:
        with torch.inference_mode():
            embedding = embedder.process(pipe, caption or " ")["prompt_embeds"].detach().cpu().to(torch.bfloat16)
        out.append((embedding[0] if embedding.dim() == 3 else embedding).contiguous())
    del pipe, embedder
    _free()
    return out


def load_embedding(path):
    import torch
    embedding = torch.load(path, map_location="cpu", weights_only=True)
    if embedding.dim() == 3:
        embedding = embedding[0]
    if embedding.dim() != 2 or not len(embedding):
        raise ValueError(f"{path}: expected a [tokens, dim] caption embedding")
    return embedding


def _free():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
