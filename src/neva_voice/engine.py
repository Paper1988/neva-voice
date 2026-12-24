from pathlib import Path

import mlx.core as mx
from mlx_audio.tts.generate import generate_audio, load_model

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "voices/references/frost.wav"
MODEL = "mlx-community/Irodori-TTS-v5-Small-fp16"


class VoiceEngine:
    def __init__(self) -> None:
        if not REFERENCE.is_file():
            raise FileNotFoundError(REFERENCE)

        self.model = load_model(model_path=MODEL)
        mx.eval(self.model.parameters())

        self._prepare_reference()

    def _prepare_reference(self) -> None:
        options = self.model._v5_options({})

        self.ref_latent, self.ref_mask = (
            self.model._v5_encode_reference(
                [str(REFERENCE)],
                max_ref_seconds=self.model.config.ref_max_seconds,
                normalize_db=options["ref_normalize_db"],
                ensure_max=bool(options["ref_ensure_max"]),
            )
        )

        mx.eval(self.ref_latent, self.ref_mask)

    def generate(
        self,
        text: str,
        output: Path,
        instruct: str | None = None,
    ) -> Path:
        if not text.strip():
            raise ValueError("Text cannot be empty")

        output = output.expanduser().resolve()

        if output.suffix.lower() != ".wav":
            raise ValueError("Output must be a WAV file")

        output.parent.mkdir(parents=True, exist_ok=True)

        success = generate_audio(
            text=text,
            model=self.model,
            ref_latent=self.ref_latent,
            ref_mask=self.ref_mask,
            lang_code="ja",
            instruct=instruct,
            output_path=str(output.parent),
            file_prefix=output.stem,
            audio_format="wav",
            join_audio=True,
            verbose=False,
        )

        if not success or not output.is_file():
            raise RuntimeError("Audio generation failed")

        return output
