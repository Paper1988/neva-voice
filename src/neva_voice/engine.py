from pathlib import Path

import mlx.core as mx
from mlx_audio.tts.generate import generate_audio, load_model
from mlx_audio.tts.models.irodori_tts.irodori_tts import Model
from mlx_audio.tts.models.irodori_tts.v5 import IrodoriDiTV5

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "voices/references/frost.wav"

MODEL = "mlx-community/Irodori-TTS-v5-Small-fp16"
DEFAULT_CACHE_LIMIT = 1024**3


class VoiceEngine:
    def __init__(
        self,
        *,
        compile_velocity: bool = True,
        cache_limit: int | None = DEFAULT_CACHE_LIMIT,
    ) -> None:
        if not REFERENCE.is_file():
            raise FileNotFoundError(REFERENCE)

        if cache_limit is not None:
            if cache_limit < 0:
                raise ValueError("Cache limit cannot be negative.")

            mx.set_cache_limit(cache_limit)

        # MLX Audio accepts Hugging Face repository IDs at runtime,
        # despite its Path-only parameter annotation.
        model = load_model(
            model_path=MODEL,  # pyright: ignore[reportArgumentType]
        )

        if not isinstance(model, Model):
            raise TypeError(f"Expected Irodori-TTS Model, got {type(model).__name__}.")

        self.model: Model = model

        mx.eval(self.model.parameters())

        self._prepare_reference()

        if compile_velocity:
            self._compile_velocity()

    def _prepare_reference(self) -> None:
        options = self.model._v5_options({})

        self.ref_latent, self.ref_mask = self.model._v5_encode_reference(
            [str(REFERENCE)],
            max_ref_seconds=self.model.config.ref_max_seconds,
            normalize_db=options["ref_normalize_db"],
            ensure_max=bool(options["ref_ensure_max"]),
        )

        mx.eval(
            self.ref_latent,
            self.ref_mask,
        )

    def _compile_velocity(self) -> None:
        dit = self.model.model

        if not isinstance(dit, IrodoriDiTV5):
            raise TypeError(f"Expected IrodoriDiTV5, got {type(dit).__name__}.")

        dit.velocity = mx.compile(
            dit.velocity,
            inputs=dit.state,
            shapeless=False,
        )

    def generate(
        self,
        text: str,
        output: Path,
        instruct: str | None = None,
    ) -> Path:
        if not text.strip():
            raise ValueError("Text cannot be empty.")

        output = output.expanduser().resolve()

        if output.suffix.lower() != ".wav":
            raise ValueError("Output must be a WAV file.")

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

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
            raise RuntimeError("Audio generation failed.")

        return output
