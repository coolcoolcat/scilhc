# Copyright (c) OpenMMLab. All rights reserved.
"""Anonymous release version of a GroundingDINO variant with structural losses.

This module keeps the original MMDetection-compatible class entry point
(`GroundingDINO`) and adds two optional structural losses for hierarchy-aware
training:

1. ``loss1``: parent-child containment.
2. ``loss2``: group-children consistency.

The code is sanitized for public release:
- no environment-specific paths,
- no credentials or service endpoints,
- concise English comments,
- optional logging disabled by default,
- a few robustness fixes for box handling and loss scaling.
"""

import copy
import inspect
import re
import warnings
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.runner.amp import autocast
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList, SampleList
from mmdet.utils import ConfigType
from ..layers import SinePositionalEncoding
from ..layers.transformer.grounding_dino_layers import (
    GroundingDinoTransformerDecoder,
    GroundingDinoTransformerEncoder,
)
from .dino import DINO
from .glip import create_positive_map, create_positive_map_label_to_token, run_ner


def clean_label_name(name: str) -> str:
    """Normalize an entity label for prompt construction."""
    name = re.sub(r"\([^)]*\)", "", name)
    name = name.replace("_", " ")
    name = re.sub(r"\s+", " ", name)
    return name.strip()


def chunk_list(items: Sequence[Any], chunk_size: int) -> List[List[Any]]:
    """Split a sequence into fixed-size chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    return [list(items[i : i + chunk_size]) for i in range(0, len(items), chunk_size)]


@MODELS.register_module()
class GroundingDINO(DINO):
    """GroundingDINO with optional hierarchy-aware structural losses.

    Supported structural losses:
    - ``loss1``: parent-child containment on predicted boxes.
    - ``loss2``: group-children consistency on predicted boxes.

    The ``loss_type`` argument can be any string that contains ``loss1`` and/or
    ``loss2`` (for example ``"loss1"``, ``"loss2"``, ``"loss1+loss2"``).
    """

    def __init__(
        self,
        language_model,
        loss_type: str = "loss1",
        *args,
        use_autocast: bool = False,
        **kwargs,
    ) -> None:
        self.loss_parent_child_weight = float(
            kwargs.pop("loss_parent_child_weight", 0.1)
        )
        self.loss_parent_child_weight_max = float(
            kwargs.pop("loss_parent_child_weight_max", 5.0)
        )
        self.loss_parent_child_floor = float(
            kwargs.pop("loss_parent_child_floor", 0.0)
        )

        self.loss_group_children_weight = float(
            kwargs.pop("loss_group_children_weight", 0.1)
        )
        self.loss_group_children_weight_max = float(
            kwargs.pop("loss_group_children_weight_max", 5.0)
        )
        self.loss_group_children_floor = float(
            kwargs.pop("loss_group_children_floor", 0.0)
        )
        self.loss_group_children_alpha = float(
            kwargs.pop("loss_group_children_alpha", 10.0)
        )

        # Logging is optional and disabled by default for the public release.
        self.print_loss_every_iter = bool(kwargs.pop("print_loss_every_iter", False))
        self.log_bbox_debug_once = bool(kwargs.pop("log_bbox_debug_once", False))

        self.loss_type = str(loss_type or "")
        self.language_model_cfg = language_model
        self._special_tokens = ". "
        self.use_autocast = use_autocast

        self._loss_iter = 0
        self._loss_config_logged = False
        self._bbox_debug_logged = False

        super().__init__(*args, **kwargs)

    def _init_layers(self) -> None:
        """Initialize transformer and text-related layers."""
        self.positional_encoding = SinePositionalEncoding(**self.positional_encoding)
        self.encoder = GroundingDinoTransformerEncoder(**self.encoder)
        self.decoder = GroundingDinoTransformerDecoder(**self.decoder)
        self.embed_dims = self.encoder.embed_dims
        self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)

        num_feats = self.positional_encoding.num_feats
        assert num_feats * 2 == self.embed_dims, (
            "embed_dims should be exactly 2 times num_feats, "
            f"but got embed_dims={self.embed_dims}, num_feats={num_feats}."
        )

        self.level_embed = nn.Parameter(
            torch.Tensor(self.num_feature_levels, self.embed_dims)
        )
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)

        self.language_model = MODELS.build(self.language_model_cfg)
        self.text_feat_map = nn.Linear(
            self.language_model.language_backbone.body.language_dim,
            self.embed_dims,
            bias=True,
        )

    def init_weights(self) -> None:
        """Initialize module weights."""
        super().init_weights()
        nn.init.constant_(self.text_feat_map.bias.data, 0)
        nn.init.xavier_uniform_(self.text_feat_map.weight.data)

    def _log(self, message: str) -> None:
        """Print an optional debug message."""
        if self.print_loss_every_iter:
            print(message)

    @staticmethod
    def _sample_has_field(sample: Any, name: str) -> bool:
        """Check whether a data sample exposes a field.

        MMEngine data samples usually support both attribute access and
        membership checks, but this helper keeps the public release tolerant to
        minor format differences.
        """
        if hasattr(sample, name):
            return True
        try:
            return name in sample
        except Exception:
            return False

    def _enabled_structural_losses(self) -> Tuple[bool, bool]:
        """Return flags for ``loss1`` and ``loss2``."""
        enabled = set(re.findall(r"loss\d+", self.loss_type))
        return "loss1" in enabled, "loss2" in enabled

    def to_enhance_text_prompts(
        self, original_caption: Sequence[str], enhanced_text_prompts: Dict[str, Dict[str, str]]
    ) -> Tuple[str, List[List[List[int]]]]:
        """Build enhanced text prompts and token spans."""
        caption_string = ""
        tokens_positive: List[List[List[int]]] = []

        for word in original_caption:
            if word in enhanced_text_prompts:
                enhanced_text_dict = enhanced_text_prompts[word]
                if "prefix" in enhanced_text_dict:
                    caption_string += enhanced_text_dict["prefix"]
                start_index = len(caption_string)
                caption_string += enhanced_text_dict.get("name", word)
                end_index = len(caption_string)
                tokens_positive.append([[start_index, end_index]])
                if "suffix" in enhanced_text_dict:
                    caption_string += enhanced_text_dict["suffix"]
            else:
                tokens_positive.append(
                    [[len(caption_string), len(caption_string) + len(word)]]
                )
                caption_string += word
            caption_string += self._special_tokens

        return caption_string, tokens_positive

    def to_plain_text_prompts(
        self, original_caption: Sequence[str]
    ) -> Tuple[str, List[List[List[int]]]]:
        """Build plain text prompts and token spans."""
        caption_string = ""
        tokens_positive: List[List[List[int]]] = []

        for word in original_caption:
            tokens_positive.append(
                [[len(caption_string), len(caption_string) + len(word)]]
            )
            caption_string += word
            caption_string += self._special_tokens

        return caption_string, tokens_positive

    def get_tokens_and_prompts(
        self,
        original_caption: Union[str, Sequence[str]],
        custom_entities: bool = False,
        enhanced_text_prompts: Optional[ConfigType] = None,
    ) -> Tuple[dict, str, List, List[str]]:
        """Tokenize a caption and build prompt metadata."""
        if isinstance(original_caption, (list, tuple)) or custom_entities:
            if custom_entities and isinstance(original_caption, str):
                original_caption = original_caption.strip(self._special_tokens)
                original_caption = original_caption.split(self._special_tokens)
                original_caption = [x for x in original_caption if len(x) > 0]

            original_caption = [clean_label_name(str(x)) for x in original_caption]

            if custom_entities and enhanced_text_prompts is not None:
                caption_string, tokens_positive = self.to_enhance_text_prompts(
                    original_caption, enhanced_text_prompts
                )
            else:
                caption_string, tokens_positive = self.to_plain_text_prompts(
                    original_caption
                )

            tokenized = self.language_model.tokenizer(
                [caption_string],
                padding="max_length" if self.language_model.pad_to_max else "longest",
                return_tensors="pt",
            )
            entities = list(original_caption)
        else:
            if not original_caption.endswith("."):
                original_caption = original_caption + self._special_tokens
            tokenized = self.language_model.tokenizer(
                [original_caption],
                padding="max_length" if self.language_model.pad_to_max else "longest",
                return_tensors="pt",
            )
            tokens_positive, noun_phrases = run_ner(original_caption)
            entities = noun_phrases
            caption_string = original_caption

        return tokenized, caption_string, tokens_positive, entities

    def get_positive_map(self, tokenized: dict, tokens_positive: List) -> Tuple[dict, Tensor]:
        """Convert token spans to positive maps."""
        positive_map = create_positive_map(
            tokenized,
            tokens_positive,
            max_num_entities=self.bbox_head.cls_branches[
                self.decoder.num_layers
            ].max_text_len,
        )
        positive_map_label_to_token = create_positive_map_label_to_token(
            positive_map, plus=1
        )
        return positive_map_label_to_token, positive_map

    def get_tokens_positive_and_prompts(
        self,
        original_caption: Union[str, Sequence[str]],
        custom_entities: bool = False,
        enhanced_text_prompt: Optional[ConfigType] = None,
        tokens_positive: Optional[List] = None,
    ) -> Tuple[Optional[dict], Union[str, List[str]], Optional[Tensor], List[str]]:
        """Return prompt text, positive maps, and entity names."""
        if tokens_positive is not None:
            if tokens_positive == -1:
                if not original_caption.endswith("."):
                    original_caption = original_caption + self._special_tokens
                return None, original_caption, None, [original_caption]

            if not original_caption.endswith("."):
                original_caption = original_caption + self._special_tokens
            tokenized = self.language_model.tokenizer(
                [original_caption],
                padding="max_length" if self.language_model.pad_to_max else "longest",
                return_tensors="pt",
            )
            positive_map_label_to_token, positive_map = self.get_positive_map(
                tokenized, tokens_positive
            )

            entities = []
            for token_positive in tokens_positive:
                instance_entities = []
                for span in token_positive:
                    instance_entities.append(original_caption[span[0] : span[1]])
                entities.append(" / ".join(instance_entities))
            return positive_map_label_to_token, original_caption, positive_map, entities

        chunked_size = self.test_cfg.get("chunked_size", -1)
        if not self.training and chunked_size > 0:
            assert isinstance(original_caption, (list, tuple)) or custom_entities is True
            return self.get_tokens_positive_and_prompts_chunked(
                original_caption, enhanced_text_prompt
            )

        tokenized, caption_string, tokens_positive, entities = self.get_tokens_and_prompts(
            original_caption, custom_entities, enhanced_text_prompt
        )
        positive_map_label_to_token, positive_map = self.get_positive_map(
            tokenized, tokens_positive
        )
        return positive_map_label_to_token, caption_string, positive_map, entities

    def get_tokens_positive_and_prompts_chunked(
        self,
        original_caption: Union[List[str], Tuple[str, ...]],
        enhanced_text_prompts: Optional[ConfigType] = None,
    ) -> Tuple[List[dict], List[str], List[Tensor], List[List[str]]]:
        """Split long prompt lists into smaller chunks during inference."""
        chunked_size = self.test_cfg.get("chunked_size", -1)
        original_caption = [clean_label_name(item) for item in original_caption]
        original_caption_chunked = chunk_list(original_caption, chunked_size)

        positive_map_label_to_token_chunked: List[dict] = []
        caption_string_chunked: List[str] = []
        positive_map_chunked: List[Tensor] = []
        entities_chunked: List[List[str]] = []

        for caption_chunk in original_caption_chunked:
            if enhanced_text_prompts is not None:
                caption_string, tokens_positive = self.to_enhance_text_prompts(
                    caption_chunk, enhanced_text_prompts
                )
            else:
                caption_string, tokens_positive = self.to_plain_text_prompts(caption_chunk)

            tokenized = self.language_model.tokenizer(
                [caption_string], return_tensors="pt"
            )
            if tokenized.input_ids.shape[1] > self.language_model.max_tokens:
                warnings.warn(
                    "The input text is too long for the tokenizer. "
                    "Please reduce chunked_size.",
                    stacklevel=2,
                )
            positive_map_label_to_token, positive_map = self.get_positive_map(
                tokenized, tokens_positive
            )
            caption_string_chunked.append(caption_string)
            positive_map_label_to_token_chunked.append(positive_map_label_to_token)
            positive_map_chunked.append(positive_map)
            entities_chunked.append(caption_chunk)

        return (
            positive_map_label_to_token_chunked,
            caption_string_chunked,
            positive_map_chunked,
            entities_chunked,
        )

    def forward_transformer(
        self,
        img_feats: Tuple[Tensor, ...],
        text_dict: Dict[str, Tensor],
        batch_data_samples: OptSampleList = None,
    ) -> Dict[str, Tensor]:
        """Run the encoder-decoder stack."""
        encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer(
            img_feats, batch_data_samples
        )
        encoder_outputs_dict = self.forward_encoder(
            **encoder_inputs_dict, text_dict=text_dict
        )
        tmp_dec_in, head_inputs_dict = self.pre_decoder(
            **encoder_outputs_dict, batch_data_samples=batch_data_samples
        )
        decoder_inputs_dict.update(tmp_dec_in)

        decoder_outputs_dict = self.forward_decoder(**decoder_inputs_dict)
        head_inputs_dict.update(decoder_outputs_dict)
        return head_inputs_dict

    def forward_encoder(
        self,
        feat: Tensor,
        feat_mask: Tensor,
        feat_pos: Tensor,
        spatial_shapes: Tensor,
        level_start_index: Tensor,
        valid_ratios: Tensor,
        text_dict: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """Run the transformer encoder."""
        text_token_mask = text_dict["text_token_mask"]
        memory, memory_text = self.encoder(
            query=feat,
            query_pos=feat_pos,
            key_padding_mask=feat_mask,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            memory_text=text_dict["embedded"],
            text_attention_mask=~text_token_mask,
            position_ids=text_dict["position_ids"],
            text_self_attention_masks=text_dict["masks"],
        )
        return dict(
            memory=memory,
            memory_mask=feat_mask,
            spatial_shapes=spatial_shapes,
            memory_text=memory_text,
            text_token_mask=text_token_mask,
        )

    def pre_decoder(
        self,
        memory: Tensor,
        memory_mask: Tensor,
        spatial_shapes: Tensor,
        memory_text: Tensor,
        text_token_mask: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        """Prepare decoder inputs and encoder outputs for the head."""
        batch_size, _, channels = memory.shape
        del channels  # only used for readability in the original implementation

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes
        )

        enc_outputs_class = self.bbox_head.cls_branches[self.decoder.num_layers](
            output_memory, memory_text, text_token_mask
        )
        cls_out_features = self.bbox_head.cls_branches[
            self.decoder.num_layers
        ].max_text_len
        enc_outputs_coord_unact = self.bbox_head.reg_branches[
            self.decoder.num_layers
        ](output_memory) + output_proposals

        topk_indices = torch.topk(
            enc_outputs_class.max(-1)[0], k=self.num_queries, dim=1
        )[1]
        topk_score = torch.gather(
            enc_outputs_class,
            1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features),
        )
        topk_coords_unact = torch.gather(
            enc_outputs_coord_unact,
            1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4),
        )
        topk_coords = topk_coords_unact.sigmoid()
        topk_coords_unact = topk_coords_unact.detach()

        query = self.query_embedding.weight[:, None, :]
        query = query.repeat(1, batch_size, 1).transpose(0, 1)

        if self.training:
            dn_label_query, dn_bbox_query, dn_mask, dn_meta = self.dn_query_generator(
                batch_data_samples
            )
            query = torch.cat([dn_label_query, query], dim=1)
            reference_points = torch.cat([dn_bbox_query, topk_coords_unact], dim=1)
        else:
            reference_points = topk_coords_unact
            dn_mask, dn_meta = None, None
        reference_points = reference_points.sigmoid()

        decoder_inputs_dict = dict(
            query=query,
            memory=memory,
            reference_points=reference_points,
            dn_mask=dn_mask,
            memory_text=memory_text,
            text_attention_mask=~text_token_mask,
        )

        head_inputs_dict = (
            dict(
                enc_outputs_class=topk_score,
                enc_outputs_coord=topk_coords,
                dn_meta=dn_meta,
            )
            if self.training
            else dict()
        )
        head_inputs_dict["memory_text"] = memory_text
        head_inputs_dict["text_token_mask"] = text_token_mask
        return decoder_inputs_dict, head_inputs_dict

    @staticmethod
    def _normalize_last_bbox_preds(all_bbox_preds: Any) -> Optional[Tensor]:
        """Return the last decoder layer box predictions."""
        if all_bbox_preds is None:
            return None
        if isinstance(all_bbox_preds, (list, tuple)) and len(all_bbox_preds) > 0:
            return all_bbox_preds[-1] if torch.is_tensor(all_bbox_preds[-1]) else None
        if torch.is_tensor(all_bbox_preds):
            if all_bbox_preds.dim() == 4 and all_bbox_preds.size(-1) == 4:
                return all_bbox_preds[-1]
            if all_bbox_preds.dim() == 3 and all_bbox_preds.size(-1) == 4:
                return all_bbox_preds
        return None

    def _extract_last_bbox_predictions(
        self, head_inputs_dict: Dict[str, Any]
    ) -> Optional[Tensor]:
        """Try to obtain last-layer box predictions from head inputs or head forward."""
        bbox_preds_last = None
        if "all_bbox_preds" in head_inputs_dict:
            bbox_preds_last = self._normalize_last_bbox_preds(
                head_inputs_dict.get("all_bbox_preds")
            )
        elif "bbox_preds" in head_inputs_dict:
            bbox_preds_last = self._normalize_last_bbox_preds(
                head_inputs_dict.get("bbox_preds")
            )

        if bbox_preds_last is None:
            try:
                signature = inspect.signature(self.bbox_head.forward)
                forward_kwargs = {}
                for name in signature.parameters.keys():
                    if name == "self":
                        continue
                    if name in head_inputs_dict:
                        forward_kwargs[name] = head_inputs_dict[name]

                if "memory_text" in signature.parameters and "memory_text" not in forward_kwargs:
                    forward_kwargs["memory_text"] = head_inputs_dict.get("memory_text")
                if (
                    "text_token_mask" in signature.parameters
                    and "text_token_mask" not in forward_kwargs
                ):
                    forward_kwargs["text_token_mask"] = head_inputs_dict.get(
                        "text_token_mask"
                    )

                head_out = self.bbox_head(**forward_kwargs)
                if isinstance(head_out, (tuple, list)) and len(head_out) >= 2:
                    all_bbox_preds = head_out[1]
                elif isinstance(head_out, dict):
                    all_bbox_preds = head_out.get(
                        "all_bbox_preds", head_out.get("bbox_preds")
                    )
                else:
                    all_bbox_preds = None
                bbox_preds_last = self._normalize_last_bbox_preds(all_bbox_preds)
            except Exception as exc:
                if self.log_bbox_debug_once and not self._bbox_debug_logged:
                    warnings.warn(
                        f"Failed to extract bbox predictions from bbox_head.forward: {exc}",
                        stacklevel=2,
                    )

        if (
            self.log_bbox_debug_once
            and not self._bbox_debug_logged
            and bbox_preds_last is not None
        ):
            self._bbox_debug_logged = True
            self._log(
                "[StructuralLoss] bbox prediction shape: "
                f"{tuple(bbox_preds_last.shape)}"
            )

        return bbox_preds_last

    @staticmethod
    def _attach_positive_maps_to_gt(
        batch_data_samples: SampleList, positive_maps: Sequence[Tensor]
    ) -> None:
        """Attach positive maps to ``gt_instances`` for the bbox head loss."""
        for data_sample, positive_map in zip(batch_data_samples, positive_maps):
            if not hasattr(data_sample, "gt_instances") or data_sample.gt_instances is None:
                continue
            if not hasattr(data_sample.gt_instances, "bboxes"):
                continue
            device = data_sample.gt_instances.bboxes.device
            data_sample.gt_instances.positive_maps = positive_map.to(device)

    @staticmethod
    def _sum_detection_losses(losses: Dict[str, Any], reference: Tensor) -> Tensor:
        """Aggregate all detection losses returned by ``bbox_head.loss``."""
        loss_total = None
        if isinstance(losses, dict):
            for key, value in losses.items():
                if torch.is_tensor(value) and "loss" in key:
                    loss_total = value if loss_total is None else loss_total + value
        if loss_total is None:
            return reference.sum() * 0.0
        return loss_total

    @staticmethod
    def _get_struct_rel(data_sample: Any) -> Optional[Dict[str, Any]]:
        """Read ``struct_rel`` from a data sample if present."""
        struct_rel = None
        metainfo = getattr(data_sample, "metainfo", None)
        if isinstance(metainfo, dict):
            struct_rel = metainfo.get("struct_rel")
        if struct_rel is None and hasattr(data_sample, "struct_rel"):
            struct_rel = data_sample.struct_rel
        return struct_rel if isinstance(struct_rel, dict) else None

    @staticmethod
    def _resolve_image_shape(data_sample: Any) -> Optional[Tuple[int, int]]:
        """Return ``(height, width)`` if available."""
        candidates: List[Any] = []
        metainfo = getattr(data_sample, "metainfo", None)
        if isinstance(metainfo, dict):
            candidates.extend([metainfo.get("img_shape"), metainfo.get("ori_shape")])
        if hasattr(data_sample, "img_shape"):
            candidates.append(getattr(data_sample, "img_shape"))

        for shape in candidates:
            if shape is None:
                continue
            try:
                height, width = int(shape[0]), int(shape[1])
            except Exception:
                continue
            if height > 0 and width > 0:
                return height, width
        return None

    @staticmethod
    def _normalize_gt_boxes(gt_bboxes: Tensor, img_shape: Tuple[int, int]) -> Tensor:
        """Normalize absolute xyxy boxes to the unit range."""
        height, width = img_shape
        boxes = gt_bboxes.clone()
        boxes[:, 0::2] = boxes[:, 0::2] / float(width)
        boxes[:, 1::2] = boxes[:, 1::2] / float(height)
        return boxes.clamp(min=0.0, max=1.0)

    @staticmethod
    def _pred_boxes_to_unit_xyxy(pred_boxes: Tensor) -> Tensor:
        """Convert predicted boxes to unit-range xyxy format."""
        good_xyxy_ratio = (
            (pred_boxes[:, 2] > pred_boxes[:, 0])
            & (pred_boxes[:, 3] > pred_boxes[:, 1])
        ).float().mean()

        if good_xyxy_ratio.item() > 0.8:
            boxes_xyxy = pred_boxes
        else:
            center_x, center_y, width, height = pred_boxes.unbind(dim=-1)
            x1 = center_x - width / 2.0
            y1 = center_y - height / 2.0
            x2 = center_x + width / 2.0
            y2 = center_y + height / 2.0
            boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)

        return boxes_xyxy.clamp(min=0.0, max=1.0)

    @staticmethod
    def _pairwise_iou(boxes_a: Tensor, boxes_b: Tensor, eps: float = 1e-6) -> Tensor:
        """Compute pairwise IoU between two xyxy box tensors."""
        top_left = torch.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
        bottom_right = torch.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
        width_height = (bottom_right - top_left).clamp(min=0.0)
        inter = width_height[:, :, 0] * width_height[:, :, 1]

        area_a = (
            (boxes_a[:, 2] - boxes_a[:, 0]).clamp(min=0.0)
            * (boxes_a[:, 3] - boxes_a[:, 1]).clamp(min=0.0)
        ).unsqueeze(1)
        area_b = (
            (boxes_b[:, 2] - boxes_b[:, 0]).clamp(min=0.0)
            * (boxes_b[:, 3] - boxes_b[:, 1]).clamp(min=0.0)
        ).unsqueeze(0)
        return inter / (area_a + area_b - inter + eps)

    @classmethod
    def _best_query_assignment(cls, gt_boxes_xyxy: Tensor, pred_boxes: Tensor) -> Tensor:
        """Assign each ground-truth box to the best predicted query by IoU."""
        iou = cls._pairwise_iou(gt_boxes_xyxy, pred_boxes)
        return iou.argmax(dim=1)

    @staticmethod
    def _parent_child_pairs(struct_rel: Dict[str, Any]) -> List[Tuple[int, int]]:
        """Read parent-child pairs from ``struct_rel``."""
        pairs: List[Tuple[int, int]] = []
        group_children = struct_rel.get("group_children_idx")
        if isinstance(group_children, dict) and len(group_children) > 0:
            for parent_idx, children in group_children.items():
                try:
                    parent_int = int(parent_idx)
                except Exception:
                    continue
                for child_idx in children:
                    try:
                        pairs.append((parent_int, int(child_idx)))
                    except Exception:
                        continue
            return pairs

        for edge in struct_rel.get("edges_idx", []):
            if isinstance(edge, (list, tuple)) and len(edge) == 2:
                try:
                    pairs.append((int(edge[0]), int(edge[1])))
                except Exception:
                    continue
        return pairs

    @staticmethod
    def _group_children_map(struct_rel: Dict[str, Any]) -> Dict[int, List[int]]:
        """Read a group-to-children mapping from ``struct_rel``."""
        group_children = struct_rel.get("group_children_idx")
        normalized: Dict[int, List[int]] = {}
        if isinstance(group_children, dict) and len(group_children) > 0:
            for parent_idx, children in group_children.items():
                try:
                    parent_int = int(parent_idx)
                except Exception:
                    continue
                normalized[parent_int] = []
                for child_idx in children:
                    try:
                        normalized[parent_int].append(int(child_idx))
                    except Exception:
                        continue
            return normalized

        for edge in struct_rel.get("edges_idx", []):
            if isinstance(edge, (list, tuple)) and len(edge) == 2:
                try:
                    parent_int = int(edge[0])
                    child_int = int(edge[1])
                except Exception:
                    continue
                normalized.setdefault(parent_int, []).append(child_int)
        return normalized

    def _compute_dynamic_weight(
        self,
        baseline_loss: Tensor,
        structural_loss: Tensor,
        base_weight: float,
        max_weight: float,
        floor: float,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, bool]:
        """Align structural-loss magnitude with the baseline loss.

        Returns:
            weight, g_det_norm, g_struct_norm, scale, used_dynamic
        """
        zero = baseline_loss.new_tensor(0.0)
        one = baseline_loss.new_tensor(1.0)

        if not torch.isfinite(structural_loss):
            return zero, zero, zero, zero, False

        use_dynamic = True
        if floor > 0.0 and structural_loss.detach().item() < floor:
            use_dynamic = False

        if not use_dynamic:
            return baseline_loss.new_tensor(base_weight), zero, zero, one, False

        if structural_loss.detach().abs().item() == 0.0:
            return zero, zero, zero, zero, False

        ref_param = self.query_embedding.weight
        eps = 1e-12
        grad_det = torch.autograd.grad(
            baseline_loss, ref_param, retain_graph=True, allow_unused=True
        )[0]
        grad_struct = torch.autograd.grad(
            structural_loss, ref_param, retain_graph=True, allow_unused=True
        )[0]

        grad_det_norm = zero if grad_det is None else grad_det.float().norm()
        grad_struct_norm = zero if grad_struct is None else grad_struct.float().norm()

        if (
            not torch.isfinite(grad_det_norm)
            or not torch.isfinite(grad_struct_norm)
            or grad_struct_norm.item() == 0.0
        ):
            return zero, grad_det_norm, grad_struct_norm, zero, False

        scale = (grad_det_norm / (grad_struct_norm + eps)).detach()
        weight = (baseline_loss.new_tensor(base_weight) * scale).clamp(
            min=0.0, max=max_weight
        )
        return weight, grad_det_norm, grad_struct_norm, scale, True

    def loss(
        self, batch_inputs: Tensor, batch_data_samples: SampleList
    ) -> Union[Dict[str, Tensor], List[Tensor]]:
        """Compute detection and optional structural losses."""
        text_prompts = [data_sample.text for data_sample in batch_data_samples]
        gt_labels = [data_sample.gt_instances.labels for data_sample in batch_data_samples]

        has_tokens_positive = self._sample_has_field(
            batch_data_samples[0], "tokens_positive"
        )
        if has_tokens_positive:
            tokens_positive = [
                data_sample.tokens_positive for data_sample in batch_data_samples
            ]
            positive_maps = []
            for token_positive, text_prompt, gt_label in zip(
                tokens_positive, text_prompts, gt_labels
            ):
                tokenized = self.language_model.tokenizer(
                    [text_prompt],
                    padding="max_length"
                    if self.language_model.pad_to_max
                    else "longest",
                    return_tensors="pt",
                )
                current_tokens_positive = [
                    token_positive[label.item()] for label in gt_label
                ]
                _, positive_map = self.get_positive_map(
                    tokenized, current_tokens_positive
                )
                positive_maps.append(positive_map)
            new_text_prompts = text_prompts
        else:
            new_text_prompts = []
            positive_maps = []
            if len(set(text_prompts)) == 1:
                tokenized, caption_string, tokens_positive, _ = self.get_tokens_and_prompts(
                    text_prompts[0], True
                )
                new_text_prompts = [caption_string] * len(batch_data_samples)
                for gt_label in gt_labels:
                    current_tokens_positive = [tokens_positive[label] for label in gt_label]
                    _, positive_map = self.get_positive_map(
                        tokenized, current_tokens_positive
                    )
                    positive_maps.append(positive_map)
            else:
                for text_prompt, gt_label in zip(text_prompts, gt_labels):
                    tokenized, caption_string, tokens_positive, _ = self.get_tokens_and_prompts(
                        text_prompt, True
                    )
                    current_tokens_positive = [tokens_positive[label] for label in gt_label]
                    _, positive_map = self.get_positive_map(
                        tokenized, current_tokens_positive
                    )
                    positive_maps.append(positive_map)
                    new_text_prompts.append(caption_string)

        text_dict = self.language_model(new_text_prompts)
        if self.text_feat_map is not None:
            text_dict["embedded"] = self.text_feat_map(text_dict["embedded"])

        if self.use_autocast:
            with autocast(enabled=True):
                visual_features = self.extract_feat(batch_inputs)
        else:
            visual_features = self.extract_feat(batch_inputs)

        head_inputs_dict = self.forward_transformer(
            visual_features, text_dict, batch_data_samples
        )
        bbox_preds_last = self._extract_last_bbox_predictions(head_inputs_dict)
        self._attach_positive_maps_to_gt(batch_data_samples, positive_maps)

        losses = self.bbox_head.loss(
            **head_inputs_dict, batch_data_samples=batch_data_samples
        )
        det_total = self._sum_detection_losses(losses, batch_inputs)

        use_loss1, use_loss2 = self._enabled_structural_losses()

        pc_raw = det_total.new_tensor(0.0)
        pc_weight = det_total.new_tensor(0.0)
        pc_loss = det_total.new_tensor(0.0)
        pc_ratio = det_total.new_tensor(0.0)
        pc_g_det = det_total.new_tensor(0.0)
        pc_g_struct = det_total.new_tensor(0.0)
        pc_scale = det_total.new_tensor(1.0)
        pc_dynamic = False

        if use_loss1:
            pc_raw = self.loss_parent_child(batch_data_samples, bbox_preds_last)
            (
                pc_weight,
                pc_g_det,
                pc_g_struct,
                pc_scale,
                pc_dynamic,
            ) = self._compute_dynamic_weight(
                det_total,
                pc_raw,
                self.loss_parent_child_weight,
                self.loss_parent_child_weight_max,
                self.loss_parent_child_floor,
            )
            pc_loss = pc_weight * pc_raw

        gc_raw = det_total.new_tensor(0.0)
        gc_weight = det_total.new_tensor(0.0)
        gc_loss = det_total.new_tensor(0.0)
        gc_ratio = det_total.new_tensor(0.0)
        gc_g_det = det_total.new_tensor(0.0)
        gc_g_struct = det_total.new_tensor(0.0)
        gc_scale = det_total.new_tensor(1.0)
        gc_dynamic = False

        if use_loss2:
            gc_raw = self.loss_group_children(batch_data_samples, bbox_preds_last)
            (
                gc_weight,
                gc_g_det,
                gc_g_struct,
                gc_scale,
                gc_dynamic,
            ) = self._compute_dynamic_weight(
                det_total,
                gc_raw,
                self.loss_group_children_weight,
                self.loss_group_children_weight_max,
                self.loss_group_children_floor,
            )
            gc_loss = gc_weight * gc_raw

        total_obj = det_total + pc_loss + gc_loss
        denom = total_obj.detach() + 1e-12
        pc_ratio = pc_loss.detach() / denom
        gc_ratio = gc_loss.detach() / denom

        if not self._loss_config_logged and self.print_loss_every_iter:
            self._log(
                "[StructuralLoss] "
                f"loss_type={self.loss_type} | "
                f"pc_weight={self.loss_parent_child_weight} | "
                f"pc_weight_max={self.loss_parent_child_weight_max} | "
                f"pc_floor={self.loss_parent_child_floor} | "
                f"gc_weight={self.loss_group_children_weight} | "
                f"gc_weight_max={self.loss_group_children_weight_max} | "
                f"gc_floor={self.loss_group_children_floor} | "
                f"gc_alpha={self.loss_group_children_alpha}"
            )
            self._loss_config_logged = True

        if self.print_loss_every_iter:
            self._loss_iter += 1
            pc_scale_x = (
                float((pc_loss / (pc_raw + 1e-12)).detach().cpu().item())
                if abs(float(pc_raw.detach().cpu().item())) > 1e-12
                else -1.0
            )
            gc_scale_x = (
                float((gc_loss / (gc_raw + 1e-12)).detach().cpu().item())
                if abs(float(gc_raw.detach().cpu().item())) > 1e-12
                else -1.0
            )
            self._log(
                f"[Iter {self._loss_iter:06d}] "
                f"det={float(det_total.detach().cpu().item()):.6g}  "
                f"pc_raw={float(pc_raw.detach().cpu().item()):.6g}  "
                f"pc_final={float(pc_loss.detach().cpu().item()):.6g}  "
                f"pc/total={float(pc_ratio.detach().cpu().item()):.4f}  "
                f"pc_w={float(pc_weight.detach().cpu().item()):.3f}  "
                f"pc_scale_x={pc_scale_x:.3f}  "
                f"g_det_pc={float(pc_g_det.detach().cpu().item()):.3e}  "
                f"g_pc={float(pc_g_struct.detach().cpu().item()):.3e}  "
                f"scale_pc={float(pc_scale.detach().cpu().item()):.3f}  "
                f"dyn_pc={'T' if pc_dynamic else 'F'}  ||  "
                f"gc_raw={float(gc_raw.detach().cpu().item()):.6g}  "
                f"gc_final={float(gc_loss.detach().cpu().item()):.6g}  "
                f"gc/total={float(gc_ratio.detach().cpu().item()):.4f}  "
                f"gc_w={float(gc_weight.detach().cpu().item()):.3f}  "
                f"gc_scale_x={gc_scale_x:.3f}  "
                f"g_det_gc={float(gc_g_det.detach().cpu().item()):.3e}  "
                f"g_gc={float(gc_g_struct.detach().cpu().item()):.3e}  "
                f"scale_gc={float(gc_scale.detach().cpu().item()):.3f}  "
                f"dyn_gc={'T' if gc_dynamic else 'F'}"
            )

            if (
                self._loss_iter % 20 == 0
                and bbox_preds_last is not None
                and torch.is_tensor(bbox_preds_last)
                and use_loss1
            ):
                try:
                    grad_det_bbox = torch.autograd.grad(
                        det_total,
                        bbox_preds_last,
                        retain_graph=True,
                        allow_unused=True,
                    )[0]
                    grad_pc_bbox = torch.autograd.grad(
                        pc_loss,
                        bbox_preds_last,
                        retain_graph=True,
                        allow_unused=True,
                    )[0]
                    grad_det_norm = (
                        -1.0
                        if grad_det_bbox is None
                        else float(grad_det_bbox.detach().norm().item())
                    )
                    grad_pc_norm = (
                        -1.0
                        if grad_pc_bbox is None
                        else float(grad_pc_bbox.detach().norm().item())
                    )
                    grad_ratio = (
                        -1.0
                        if grad_det_norm <= 0
                        else grad_pc_norm / (grad_det_norm + 1e-12)
                    )
                    self._log(
                        f"[Iter {self._loss_iter:06d}] "
                        f"grad_norm(det->bbox)={grad_det_norm:.6f}  "
                        f"grad_norm(pc->bbox)={grad_pc_norm:.6f}  "
                        f"grad_ratio(pc/det)={grad_ratio:.6f}"
                    )
                except Exception as exc:
                    self._log(
                        f"[Iter {self._loss_iter:06d}] gradient probe failed: {exc}"
                    )

        return {
            "loss_det": det_total,
            "loss_parent_child": pc_loss,
            "loss_group_children": gc_loss,
            "pc_ratio": pc_ratio,
            "gc_ratio": gc_ratio,
        }

    def predict(
        self, batch_inputs: Tensor, batch_data_samples: SampleList, rescale: bool = True
    ) -> SampleList:
        """Run inference."""
        text_prompts = []
        enhanced_text_prompts = []
        tokens_positives = []
        for data_sample in batch_data_samples:
            text_prompts.append(data_sample.text)
            if self._sample_has_field(data_sample, "caption_prompt"):
                enhanced_text_prompts.append(data_sample.caption_prompt)
            else:
                enhanced_text_prompts.append(None)
            if hasattr(data_sample, "get"):
                tokens_positives.append(data_sample.get("tokens_positive", None))
            else:
                tokens_positives.append(
                    getattr(data_sample, "tokens_positive", None)
                )

        if self._sample_has_field(batch_data_samples[0], "custom_entities"):
            custom_entities = batch_data_samples[0].custom_entities
        else:
            custom_entities = False

        if len(text_prompts) == 1:
            positive_maps_and_prompts = [
                self.get_tokens_positive_and_prompts(
                    text_prompts[0],
                    custom_entities,
                    enhanced_text_prompts[0],
                    tokens_positives[0],
                )
            ] * len(batch_inputs)
        else:
            positive_maps_and_prompts = [
                self.get_tokens_positive_and_prompts(
                    text_prompt,
                    custom_entities,
                    enhanced_text_prompt,
                    tokens_positive,
                )
                for text_prompt, enhanced_text_prompt, tokens_positive in zip(
                    text_prompts, enhanced_text_prompts, tokens_positives
                )
            ]

        token_positive_maps, text_prompts, _, entities = zip(
            *positive_maps_and_prompts
        )

        visual_feats = self.extract_feat(batch_inputs)

        if isinstance(text_prompts[0], list):
            assert len(batch_inputs) == 1, "Chunked inference only supports batch size 1."
            count = 0
            results_list = []
            entities = [[item for sublist in entities[0] for item in sublist]]

            for chunk_index in range(len(text_prompts[0])):
                text_prompts_once = [text_prompts[0][chunk_index]]
                token_positive_maps_once = token_positive_maps[0][chunk_index]
                text_dict = self.language_model(text_prompts_once)
                if self.text_feat_map is not None:
                    text_dict["embedded"] = self.text_feat_map(text_dict["embedded"])

                batch_data_samples[0].token_positive_map = token_positive_maps_once
                head_inputs_dict = self.forward_transformer(
                    copy.deepcopy(visual_feats), text_dict, batch_data_samples
                )
                pred_instances = self.bbox_head.predict(
                    **head_inputs_dict,
                    rescale=rescale,
                    batch_data_samples=batch_data_samples,
                )[0]
                if len(pred_instances) > 0:
                    pred_instances.labels += count
                count += len(token_positive_maps_once)
                results_list.append(pred_instances)
            results_list = [results_list[0].cat(results_list)]
            is_rec_tasks = [False] * len(results_list)
        else:
            text_dict = self.language_model(list(text_prompts))
            if self.text_feat_map is not None:
                text_dict["embedded"] = self.text_feat_map(text_dict["embedded"])

            is_rec_tasks = []
            for index, data_sample in enumerate(batch_data_samples):
                if token_positive_maps[index] is not None:
                    is_rec_tasks.append(False)
                else:
                    is_rec_tasks.append(True)
                data_sample.token_positive_map = token_positive_maps[index]

            head_inputs_dict = self.forward_transformer(
                visual_feats, text_dict, batch_data_samples
            )
            results_list = self.bbox_head.predict(
                **head_inputs_dict,
                rescale=rescale,
                batch_data_samples=batch_data_samples,
            )

        for data_sample, pred_instances, entity_names, is_rec_task in zip(
            batch_data_samples, results_list, entities, is_rec_tasks
        ):
            if len(pred_instances) > 0:
                label_names = []
                for label in pred_instances.labels:
                    if is_rec_task:
                        label_names.append(entity_names)
                        continue
                    if label >= len(entity_names):
                        warnings.warn(
                            "Unexpected label index during prediction. "
                            "Try custom_entities=True for more stable prompts.",
                            stacklevel=2,
                        )
                        label_names.append("unobject")
                    else:
                        label_names.append(entity_names[label])
                pred_instances.label_names = label_names
            data_sample.pred_instances = pred_instances
        return batch_data_samples

    def loss_parent_child(
        self,
        batch_data_samples: SampleList,
        bbox_preds_last: Optional[Tensor] = None,
    ) -> Tensor:
        """Parent-child containment loss on predicted boxes.

        Each GT node is matched to the predicted query with maximum IoU. For
        every parent-child pair from ``struct_rel``, the loss penalizes the child
        box when it crosses the parent boundary.
        """
        if bbox_preds_last is None:
            return torch.tensor(0.0, device=self.query_embedding.weight.device)
        if not (
            torch.is_tensor(bbox_preds_last)
            and bbox_preds_last.dim() == 3
            and bbox_preds_last.size(-1) == 4
        ):
            return bbox_preds_last.new_tensor(0.0)

        loss = bbox_preds_last.new_tensor(0.0)
        total_pairs = 0
        used_pairs = 0
        nonzero_overflow_pairs = 0
        overflow_sum = 0.0

        for sample_index, data_sample in enumerate(batch_data_samples):
            if not hasattr(data_sample, "gt_instances") or data_sample.gt_instances is None:
                continue
            gt_instances = data_sample.gt_instances
            if not hasattr(gt_instances, "bboxes"):
                continue

            struct_rel = self._get_struct_rel(data_sample)
            if struct_rel is None:
                continue
            pairs = self._parent_child_pairs(struct_rel)
            if not pairs:
                continue

            img_shape = self._resolve_image_shape(data_sample)
            if img_shape is None:
                continue

            gt_boxes_xyxy = self._normalize_gt_boxes(gt_instances.bboxes, img_shape)
            pred_boxes_xyxy = self._pred_boxes_to_unit_xyxy(bbox_preds_last[sample_index])
            if gt_boxes_xyxy.numel() == 0 or pred_boxes_xyxy.numel() == 0:
                continue

            best_query = self._best_query_assignment(gt_boxes_xyxy, pred_boxes_xyxy)
            total_pairs += len(pairs)
            num_gt_boxes = gt_boxes_xyxy.size(0)

            for parent_idx, child_idx in pairs:
                if not (0 <= parent_idx < num_gt_boxes and 0 <= child_idx < num_gt_boxes):
                    continue
                parent_box = pred_boxes_xyxy[best_query[parent_idx]]
                child_box = pred_boxes_xyxy[best_query[child_idx]]

                overflow_left = (parent_box[0] - child_box[0]).clamp(min=0.0)
                overflow_right = (child_box[2] - parent_box[2]).clamp(min=0.0)
                overflow_top = (parent_box[1] - child_box[1]).clamp(min=0.0)
                overflow_bottom = (child_box[3] - parent_box[3]).clamp(min=0.0)

                overflow_total = (
                    overflow_left
                    + overflow_right
                    + overflow_top
                    + overflow_bottom
                )
                loss = loss + overflow_total.pow(2)
                used_pairs += 1

                overflow_value = float(overflow_total.detach().item())
                overflow_sum += overflow_value
                if overflow_value > 0:
                    nonzero_overflow_pairs += 1

        loss = loss / float(max(used_pairs, 1))

        if self.print_loss_every_iter:
            mean_overflow = overflow_sum / max(used_pairs, 1)
            self._log(
                "[StructuralLoss parent_child] "
                f"total_pairs={total_pairs}  "
                f"used_pairs={used_pairs}  "
                f"raw={float(loss.detach().item()):.6g}  "
                f"nonzero_overflow_pairs={nonzero_overflow_pairs}  "
                f"mean_overflow={mean_overflow:.6f}"
            )

        return loss

    def loss_group_children(
        self,
        batch_data_samples: SampleList,
        bbox_preds_last: Optional[Tensor] = None,
    ) -> Tensor:
        """Group-children consistency loss on predicted boxes.

        For each group node with at least two children, the loss estimates a
        soft count of contained children and penalizes groups whose predicted box
        does not contain at least two matched child boxes.
        """
        if bbox_preds_last is None:
            return torch.tensor(0.0, device=self.query_embedding.weight.device)
        if not (
            torch.is_tensor(bbox_preds_last)
            and bbox_preds_last.dim() == 3
            and bbox_preds_last.size(-1) == 4
        ):
            return bbox_preds_last.new_tensor(0.0)

        alpha = float(self.loss_group_children_alpha)
        loss = bbox_preds_last.new_tensor(0.0)
        total_groups = 0
        used_groups = 0
        soft_count_sum = 0.0

        for sample_index, data_sample in enumerate(batch_data_samples):
            if not hasattr(data_sample, "gt_instances") or data_sample.gt_instances is None:
                continue
            gt_instances = data_sample.gt_instances
            if not hasattr(gt_instances, "bboxes"):
                continue

            struct_rel = self._get_struct_rel(data_sample)
            if struct_rel is None:
                continue
            group_children = self._group_children_map(struct_rel)
            if not group_children:
                continue

            img_shape = self._resolve_image_shape(data_sample)
            if img_shape is None:
                continue

            gt_boxes_xyxy = self._normalize_gt_boxes(gt_instances.bboxes, img_shape)
            pred_boxes_xyxy = self._pred_boxes_to_unit_xyxy(bbox_preds_last[sample_index])
            if gt_boxes_xyxy.numel() == 0 or pred_boxes_xyxy.numel() == 0:
                continue

            num_gt_boxes = gt_boxes_xyxy.size(0)
            best_query = self._best_query_assignment(gt_boxes_xyxy, pred_boxes_xyxy)

            for parent_idx, children in group_children.items():
                if len(children) < 2:
                    continue
                if not (0 <= parent_idx < num_gt_boxes):
                    continue

                valid_children = [child for child in children if 0 <= child < num_gt_boxes]
                if len(valid_children) < 2:
                    continue

                total_groups += 1
                parent_box = pred_boxes_xyxy[best_query[parent_idx]]
                child_query_indices = torch.unique(
                    best_query[
                        torch.tensor(
                            valid_children,
                            device=best_query.device,
                            dtype=torch.long,
                        )
                    ]
                )

                soft_count = pred_boxes_xyxy.new_tensor(0.0)
                for child_query_idx in child_query_indices:
                    child_box = pred_boxes_xyxy[child_query_idx]
                    overflow_left = (parent_box[0] - child_box[0]).clamp(min=0.0)
                    overflow_right = (child_box[2] - parent_box[2]).clamp(min=0.0)
                    overflow_top = (parent_box[1] - child_box[1]).clamp(min=0.0)
                    overflow_bottom = (child_box[3] - parent_box[3]).clamp(min=0.0)
                    overflow = (
                        overflow_left
                        + overflow_right
                        + overflow_top
                        + overflow_bottom
                    )
                    soft_count = soft_count + torch.exp(-alpha * overflow)

                penalty = F.relu(2.0 - soft_count).pow(2)
                loss = loss + penalty
                used_groups += 1
                soft_count_sum += float(soft_count.detach().item())

        loss = loss / float(max(used_groups, 1))

        if self.print_loss_every_iter:
            mean_soft_count = soft_count_sum / max(used_groups, 1)
            self._log(
                "[StructuralLoss group_children] "
                f"total_groups={total_groups}  "
                f"used_groups={used_groups}  "
                f"raw={float(loss.detach().item()):.6g}  "
                f"mean_softcnt={mean_soft_count:.6f}"
            )

        return loss

    def loss_no_child_in_non_group(self, batch_data_samples: SampleList) -> Tensor:
        """Auxiliary penalty for non-group boxes that incorrectly contain children.

        This helper is not used by default in ``loss`` but is kept as an
        optional utility for future experiments.
        """
        loss_device = self.query_embedding.weight.device
        loss = torch.tensor(0.0, device=loss_device)

        for data_sample in batch_data_samples:
            if not hasattr(data_sample, "non_group_boxes"):
                continue
            gt_instances = getattr(data_sample, "gt_instances", None)
            if gt_instances is None or not hasattr(gt_instances, "bboxes"):
                continue

            non_group_boxes = data_sample.non_group_boxes
            bboxes = gt_instances.bboxes
            for box_idx, children_indices in non_group_boxes.items():
                if box_idx < 0 or box_idx >= len(bboxes):
                    continue
                num_children = len(children_indices)
                if num_children > 0:
                    loss = loss + (num_children ** 2) * 5.0

        return loss * 0.2
