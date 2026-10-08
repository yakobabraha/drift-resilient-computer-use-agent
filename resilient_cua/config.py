"""Define the shared thresholds and execution limits for the hybrid agent."""
from dataclasses import dataclass


@dataclass(frozen=True)
class AgentConfig:
    """Control parameters for the hierarchical policy."""

    confidence_threshold: float = 0.72
    # In the reference architecture, System 1 is specifically the cached
    # visual-anchor reflex. Structural-only grounding is still supported, but
    # callers must opt into it explicitly as an ablation.
    require_visual_anchor_for_fast_path: bool = True
    structural_weight: float = 0.35
    visual_weight: float = 0.65
    # Ignore weak, unrelated structural/OCR candidates when they would only
    # dilute an otherwise verified visual-anchor match. Explicit uncertainty
    # and conflicts still participate in fusion regardless of this floor.
    min_structural_fusion_confidence: float = 0.5
    template_search_radius: int = 48
    template_padding: int = 3
    max_steps: int = 30
    fast_path_latency_ms: float = 8.0
    active_perception_latency_ms: float = 2.0
    vlm_latency_ms: float = 650.0
    min_template_variance: float = 2.0
    anchor_direct_match_threshold: float = 0.97

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0, 1]")
        if abs(self.structural_weight + self.visual_weight - 1.0) > 1e-9:
            raise ValueError("perception weights must sum to 1")
        if not 0.0 <= self.min_structural_fusion_confidence <= 1.0:
            raise ValueError(
                "min_structural_fusion_confidence must be in [0, 1]"
            )
        if not 0.0 <= self.anchor_direct_match_threshold <= 1.0:
            raise ValueError("anchor_direct_match_threshold must be in [0, 1]")
