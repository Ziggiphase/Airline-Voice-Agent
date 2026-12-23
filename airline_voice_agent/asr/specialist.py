"""
Third benchmark model: Meta's Massively Multilingual Speech (MMS).

Chosen deliberately as an architecture *different* from Whisper (Wav2Vec2 +
per-language adapters rather than an encoder-decoder), so the 3-model
benchmark compares Sahara against two genuinely different open approaches,
not two flavours of the same one.

MMS uses ISO 639-3 language codes internally, confirmed against the model's
supported-language list on Hugging Face:
    yor -> Yoruba, swh -> Swahili, amh -> Amharic
https://huggingface.co/facebook/mms-1b-all

Swap-in note: if you want to add your own Yoruba-specialist comparison
(e.g. NCAIR1/Yoruba-ASR or LyngualLabs/whisper-small-yoruba from earlier
work) as a bonus 4th row for the Yoruba pair specifically, reuse
`asr.whisper_general.WhisperGeneralASR` pointed at that checkpoint, or add a
small HF `pipeline("automatic-speech-recognition", model=...)` wrapper here
following the same ASRModel interface.
"""

from __future__ import annotations

from asr.base import ASRModel

_ISO_639_1_TO_MMS = {"yo": "yor", "sw": "swh", "am": "amh", "en": "eng"}


class MMSASR(ASRModel):
    name = "mms-1b-all"

    def __init__(self, model_id: str = "facebook/mms-1b-all", device: str | None = None):
        # Lazy import: keeps this module importable (for tests, for the
        # router/classifier-only parts of the pipeline) without requiring
        # torch + transformers + a multi-GB checkpoint download.
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to(self.device)
        self._loaded_lang: str | None = None

    def _ensure_adapter_loaded(self, language_code: str) -> str:
        mms_lang = _ISO_639_1_TO_MMS.get(language_code)
        if mms_lang is None:
            raise ValueError(
                f"No MMS language mapping for '{language_code}'. "
                f"Known: {list(_ISO_639_1_TO_MMS)}"
            )
        if mms_lang != self._loaded_lang:
            # Swapping the language adapter is what makes one checkpoint
            # cover 1000+ languages -- cheap relative to a full model load.
            self.processor.tokenizer.set_target_lang(mms_lang)
            self.model.load_adapter(mms_lang)
            self._loaded_lang = mms_lang
        return mms_lang

    def _transcribe_impl(self, audio_path: str, language_code: str) -> tuple[str, dict]:
        import torchaudio

        mms_lang = self._ensure_adapter_loaded(language_code)

        waveform, sample_rate = torchaudio.load(audio_path)
        if waveform.shape[0] > 1:  # downmix stereo -> mono
            waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != 16_000:
            waveform = torchaudio.functional.resample(waveform, sample_rate, 16_000)

        inputs = self.processor(
            waveform.squeeze().numpy(), sampling_rate=16_000, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with self._torch.no_grad():
            logits = self.model(**inputs).logits
        ids = self._torch.argmax(logits, dim=-1)[0]
        text = self.processor.decode(ids)

        return text.strip(), {"mms_lang_adapter": mms_lang}
