from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelProfile:
    name: str
    model_name_or_path: str
    expected_vram_gb: float
    recommended_batch_size: int
    recommended_max_image_width: int
    recommended_max_target_length: int
    notes: str


MODEL_PROFILES: dict[str, ModelProfile] = {
    "trocr_base_handwritten": ModelProfile(
        name="trocr_base_handwritten",
        model_name_or_path="microsoft/trocr-base-handwritten",
        expected_vram_gb=10.0,
        recommended_batch_size=4,
        recommended_max_image_width=1024,
        recommended_max_target_length=256,
        notes="Stable default fallback for RTX 3060 12GB or limited VRAM.",
    ),
    "trocr_large_handwritten": ModelProfile(
        name="trocr_large_handwritten",
        model_name_or_path="microsoft/trocr-large-handwritten",
        expected_vram_gb=24.0,
        recommended_batch_size=2,
        recommended_max_image_width=1280,
        recommended_max_target_length=320,
        notes="Higher-capacity TrOCR profile for 24GB+ VRAM. Not recommended as default on RTX 3060.",
    ),
    "trocr_large_domain_adapt": ModelProfile(
        name="trocr_large_domain_adapt",
        model_name_or_path="training/checkpoints/trocr_large/stage2_mixed_public/best",
        expected_vram_gb=24.0,
        recommended_batch_size=2,
        recommended_max_image_width=1280,
        recommended_max_target_length=320,
        notes="Continue from Stage 2 best checkpoint with lower LR and weaker augmentation on custom A4/lined/grid data.",
    ),
    "htr_vt_research_placeholder": ModelProfile(
        name="htr_vt_research_placeholder",
        model_name_or_path="",
        expected_vram_gb=24.0,
        recommended_batch_size=1,
        recommended_max_image_width=1280,
        recommended_max_target_length=320,
        notes="Research placeholder only. Requires separate HTR-VT implementation or external repo integration.",
    ),
}


def get_model_profile(name: str) -> ModelProfile:
    try:
        return MODEL_PROFILES[name]
    except KeyError as exc:
        allowed = ", ".join(sorted(MODEL_PROFILES))
        raise ValueError(f"Unknown model profile '{name}'. Available profiles: {allowed}") from exc


def is_large_profile(profile_name: str) -> bool:
    return profile_name in {"trocr_large_handwritten", "trocr_large_domain_adapt"}


def describe_profiles() -> list[dict[str, object]]:
    return [
        {
            "name": profile.name,
            "model_name_or_path": profile.model_name_or_path,
            "expected_vram_gb": profile.expected_vram_gb,
            "recommended_batch_size": profile.recommended_batch_size,
            "recommended_max_image_width": profile.recommended_max_image_width,
            "recommended_max_target_length": profile.recommended_max_target_length,
            "notes": profile.notes,
        }
        for profile in MODEL_PROFILES.values()
    ]
