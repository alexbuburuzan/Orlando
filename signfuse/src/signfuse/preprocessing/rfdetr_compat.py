"""Let rf-detr import against ``transformers`` 4.x (LTX-2's venv pins 4.57; rf-detr targets 5.x).

Two gaps, both in the backbone mixins ``rfdetr.models.backbone.dinov2_with_windowed_attn`` uses:

  * ``BackboneConfigMixin`` / ``BackboneMixin`` moved to the top-level namespace in 5.x; in 4.x
    they live in ``transformers.utils.backbone_utils``. A re-export, no behaviour change.
  * ``BackboneMixin._init_transformers_backbone`` takes ``config`` in 4.x and reads ``self.config``
    in 5.x. rf-detr sets ``self.config`` via ``super().__init__(config)`` on the line before it
    calls the method with no argument, so defaulting the parameter to ``self.config`` passes the
    identical object -- verified: the one call site resolves that way.

Call :func:`install` before importing ``rfdetr``. A no-op on transformers 5.x.
"""

from __future__ import annotations


def install() -> None:
    import transformers

    if hasattr(transformers, "BackboneMixin"):  # 5.x: nothing to patch
        return

    from transformers.utils.backbone_utils import BackboneConfigMixin, BackboneMixin

    transformers.BackboneConfigMixin = BackboneConfigMixin
    transformers.BackboneMixin = BackboneMixin

    original = BackboneMixin._init_transformers_backbone

    def _init_transformers_backbone(self, config=None) -> None:
        return original(self, self.config if config is None else config)

    BackboneMixin._init_transformers_backbone = _init_transformers_backbone
