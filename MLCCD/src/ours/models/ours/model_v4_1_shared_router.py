import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HierarchicalEvidenceNetwork(nn.Module):
    def __init__(
        self,
        input_dim=2048,
        hidden_dim=1024,
        fusion_dim=512,
        dropout=0.1,
        num_heads=8,
        num_layer_blocks=1,
        query_keep_ratio=0.3,
        text_query_keep_ratio=0.1,
        evolution_keep_ratio=0.5,
        route_top_k=4,
        min_keep_tokens=1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.query_keep_ratio = query_keep_ratio
        self.text_query_keep_ratio = text_query_keep_ratio
        self.evolution_keep_ratio = evolution_keep_ratio
        self.route_top_k = route_top_k
        self.min_keep_tokens = min_keep_tokens

        self.query_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
        )
        self.token_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
        )
        self.feature_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.layer_position_proj = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
        )
        self.modality_embeddings = nn.Parameter(torch.zeros(2, hidden_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layer_blocks)

        self.consistency_builder = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.conflict_builder = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        evidence_encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.consistency_encoder = nn.TransformerEncoder(evidence_encoder_layer, num_layers=num_layer_blocks)
        self.conflict_encoder = nn.TransformerEncoder(evidence_encoder_layer, num_layers=num_layer_blocks)

        self.consistency_strength = self._make_scorer(hidden_dim)
        self.conflict_strength = self._make_scorer(hidden_dim)

        reliability_dim = 6
        router_input_dim = hidden_dim * 2 + reliability_dim
        self.consistency_router = nn.Sequential(
            nn.LayerNorm(router_input_dim),
            nn.Linear(router_input_dim, max(1, hidden_dim // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(1, hidden_dim // 2), 1),
        )
        self.conflict_router = nn.Sequential(
            nn.LayerNorm(router_input_dim),
            nn.Linear(router_input_dim, max(1, hidden_dim // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(1, hidden_dim // 2), 1),
        )
        self.conflict_router = self.consistency_router

        classifier_input_dim = hidden_dim * 5 + reliability_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_input_dim),
            nn.Linear(classifier_input_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, max(1, fusion_dim // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(1, fusion_dim // 2), 1),
        )

        self.evolution_scale = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _make_scorer(hidden_dim):
        return nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, max(1, hidden_dim // 2)),
            nn.Tanh(),
            nn.Linear(max(1, hidden_dim // 2), 1),
        )

    @staticmethod
    def _masked_softmax(scores, mask, dim=-1):
        mask = mask.to(device=scores.device, dtype=torch.bool)
        masked_scores = scores.masked_fill(~mask, -10000.0)
        probs = torch.softmax(masked_scores, dim=dim) * mask.to(dtype=scores.dtype)
        denom = probs.sum(dim=dim, keepdim=True).clamp_min(torch.finfo(scores.dtype).eps)
        return probs / denom

    @staticmethod
    def _masked_topk_by_ratio(scores, mask, keep_ratio, min_keep):
        mask = mask.to(device=scores.device, dtype=torch.bool)
        original_shape = scores.shape
        num_tokens = original_shape[-1]
        flat_scores = scores.reshape(-1, num_tokens)
        flat_mask = mask.reshape(-1, num_tokens)
        counts = flat_mask.sum(dim=-1)
        max_count = int(counts.max().item())
        if max_count == 0:
            return torch.zeros_like(mask, dtype=torch.bool)

        keep = torch.ceil(counts.to(dtype=torch.float32) * float(keep_ratio)).to(dtype=torch.long)
        keep = keep.clamp_min(int(min_keep))
        keep = torch.minimum(keep, counts)

        masked_scores = flat_scores.masked_fill(~flat_mask, -10000.0)
        _, top_indices = torch.topk(masked_scores, k=max_count, dim=-1)
        ranks = torch.arange(max_count, device=scores.device).unsqueeze(0)
        keep_mask = ranks < keep.unsqueeze(1)

        flat_selected = torch.zeros_like(flat_mask)
        flat_selected.scatter_(1, top_indices, keep_mask)
        flat_selected = flat_selected & flat_mask
        return flat_selected.reshape(original_shape)

    @staticmethod
    def _masked_topk_by_count(scores, mask, keep_count):
        mask = mask.to(device=scores.device, dtype=torch.bool)
        original_shape = scores.shape
        num_tokens = original_shape[-1]
        flat_scores = scores.reshape(-1, num_tokens)
        flat_mask = mask.reshape(-1, num_tokens)
        counts = flat_mask.sum(dim=-1)
        max_count = int(counts.max().clamp_max(int(keep_count)).item())
        if max_count == 0:
            return torch.zeros_like(mask, dtype=torch.bool)

        keep = counts.clamp_max(int(keep_count))
        masked_scores = flat_scores.masked_fill(~flat_mask, -10000.0)
        _, top_indices = torch.topk(masked_scores, k=max_count, dim=-1)
        ranks = torch.arange(max_count, device=scores.device).unsqueeze(0)
        keep_mask = ranks < keep.unsqueeze(1)

        flat_selected = torch.zeros_like(flat_mask)
        flat_selected.scatter_(1, top_indices, keep_mask)
        flat_selected = flat_selected & flat_mask
        return flat_selected.reshape(original_shape)

    @staticmethod
    def _masked_entropy_confidence(probs, mask):
        mask = mask.to(device=probs.device, dtype=torch.bool)
        available = mask.any(dim=-1, keepdim=True).to(dtype=probs.dtype)
        counts = mask.sum(dim=-1, keepdim=True).to(dtype=probs.dtype).clamp_min(1.0)
        entropy = -(probs * (probs.clamp_min(torch.finfo(probs.dtype).eps)).log()).sum(dim=-1, keepdim=True)
        max_entropy = counts.clamp_min(2.0).log()
        confidence = 1.0 - entropy / max_entropy
        return confidence.clamp(0.0, 1.0) * available

    @staticmethod
    def _last_valid_indices(attention_mask):
        positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
        masked_positions = positions.unsqueeze(0) * attention_mask.to(dtype=positions.dtype)
        return masked_positions.max(dim=1).values

    @staticmethod
    def _layer_position(num_layers, device, dtype, projector):
        if num_layers == 1:
            depth = torch.zeros(1, 1, device=device, dtype=dtype)
        else:
            depth = torch.linspace(0.0, 1.0, num_layers, device=device, dtype=dtype).unsqueeze(-1)
        return projector(depth).unsqueeze(0)

    @staticmethod
    def _weighted_pool(layer_features, weights):
        pooled = (layer_features * weights.unsqueeze(-1)).sum(dim=2)
        available = weights.sum(dim=-1, keepdim=True).gt(0).to(dtype=layer_features.dtype)
        return pooled * available, available

    @staticmethod
    def _mixup_features(features, mixup_perm, mixup_lam):
        return mixup_lam * features + (1 - mixup_lam) * features[mixup_perm]

    def _build_query_filter(self, layer_features, text_mask, image_mask, attention_mask):
        batch_size, _, seq_len, _ = layer_features.shape
        final_layer = layer_features[:, -1]
        last_indices = self._last_valid_indices(attention_mask)
        query = final_layer[torch.arange(batch_size, device=final_layer.device), last_indices]

        query_hidden = self.query_proj(query)
        token_hidden = self.token_proj(final_layer)
        query_logits = (token_hidden * query_hidden[:, None, :]).sum(dim=-1) / math.sqrt(self.hidden_dim)

        query_position_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
        query_position_mask.scatter_(1, last_indices[:, None], True)
        text_candidates = text_mask & ~query_position_mask
        empty_text = ~text_candidates.any(dim=1, keepdim=True)
        text_candidates = torch.where(empty_text, text_mask, text_candidates)

        text_query_mask = self._masked_topk_by_ratio(
            scores=query_logits,
            mask=text_candidates,
            keep_ratio=self.text_query_keep_ratio,
            min_keep=self.min_keep_tokens,
        )
        image_query_mask = self._masked_topk_by_ratio(
            scores=query_logits,
            mask=image_mask,
            keep_ratio=self.query_keep_ratio,
            min_keep=self.min_keep_tokens,
        )

        text_query_probs = self._masked_softmax(query_logits, text_query_mask, dim=-1)
        image_query_probs = self._masked_softmax(query_logits, image_query_mask, dim=-1)
        text_full_probs = self._masked_softmax(query_logits, text_candidates, dim=-1)
        image_full_probs = self._masked_softmax(query_logits, image_mask, dim=-1)

        query_confidence = torch.cat(
            [
                self._masked_entropy_confidence(text_full_probs, text_candidates),
                self._masked_entropy_confidence(image_full_probs, image_mask),
            ],
            dim=-1,
        )
        return query_hidden, query_logits, text_query_mask, image_query_mask, text_query_probs, image_query_probs, query_confidence

    def _build_evolution_filter(
        self,
        layer_features,
        query_logits,
        query_mask,
        query_probs,
        modality_mask,
    ):
        batch_size, num_layers, seq_len, _ = layer_features.shape
        evolution = layer_features.new_zeros(batch_size, num_layers, seq_len)
        if num_layers > 1:
            delta = layer_features[:, 1:] - layer_features[:, :-1]
            evolution[:, 1:] = torch.linalg.vector_norm(delta.float(), dim=-1).to(dtype=layer_features.dtype)

        layer_mask = modality_mask[:, None, :] & query_mask[:, None, :]
        layer_mask = layer_mask.expand(-1, num_layers, -1)
        counts = layer_mask.sum(dim=-1, keepdim=True).to(dtype=layer_features.dtype).clamp_min(1.0)
        evo_mean = (evolution * layer_mask.to(dtype=layer_features.dtype)).sum(dim=-1, keepdim=True) / counts
        evo_var = (
            ((evolution - evo_mean) ** 2) * layer_mask.to(dtype=layer_features.dtype)
        ).sum(dim=-1, keepdim=True) / counts
        evo_std = evo_var.clamp_min(torch.finfo(layer_features.dtype).eps).sqrt()
        evo_norm = (evolution - evo_mean) / evo_std
        evo_norm = evo_norm.masked_fill(~layer_mask, -10000.0)

        evo_mask = self._masked_topk_by_ratio(
            scores=evo_norm,
            mask=layer_mask,
            keep_ratio=self.evolution_keep_ratio,
            min_keep=self.min_keep_tokens,
        )

        scale = F.softplus(self.evolution_scale)
        combined_scores = query_logits[:, None, :] + scale * evo_norm
        token_weights = self._masked_softmax(combined_scores, evo_mask, dim=-1)

        pooled, available = self._weighted_pool(layer_features, token_weights)
        relevance = (token_weights * query_probs[:, None, :]).sum(dim=-1, keepdim=True)
        evolution_score = (token_weights * torch.sigmoid(evo_norm)).sum(dim=-1, keepdim=True)
        return pooled, available, token_weights, relevance, evolution_score

    def _route_evidence(self, evidence_layers, query_hidden, reliability, available, router):
        batch_size, num_layers, _ = evidence_layers.shape
        router_query = query_hidden[:, None, :].expand(batch_size, num_layers, -1)
        router_input = torch.cat([evidence_layers, router_query, reliability], dim=-1)
        route_logits = router(router_input).squeeze(-1)

        available = available.squeeze(-1).bool()
        no_available = ~available.any(dim=1)
        if no_available.any():
            available = available.clone()
            available[no_available, 0] = True

        route_mask = self._masked_topk_by_count(route_logits, available, self.route_top_k)
        route_weights = self._masked_softmax(route_logits, route_mask, dim=1)
        routed = (evidence_layers * route_weights.unsqueeze(-1)).sum(dim=1)
        return routed, route_weights, route_logits

    def forward(
        self,
        layer_wise_feature,
        image_mask=None,
        text_mask=None,
        attention_mask=None,
        mixup_perm=None,
        mixup_lam=None,
    ):
        layer_features = layer_wise_feature.permute(1, 0, 2, 3).contiguous()
        if attention_mask is None:
            attention_mask = layer_features.new_ones(layer_features.shape[0], layer_features.shape[2]).bool()
        else:
            attention_mask = attention_mask.to(device=layer_features.device).bool()
        text_mask = text_mask.to(device=layer_features.device).bool()
        image_mask = image_mask.to(device=layer_features.device).bool()

        (
            query_hidden,
            query_logits,
            text_query_mask,
            image_query_mask,
            text_query_probs,
            image_query_probs,
            query_confidence,
        ) = self._build_query_filter(
            layer_features=layer_features,
            text_mask=text_mask,
            image_mask=image_mask,
            attention_mask=attention_mask,
        )

        text_by_layer, text_available, text_token_weights, text_relevance, text_evolution = self._build_evolution_filter(
            layer_features=layer_features,
            query_logits=query_logits,
            query_mask=text_query_mask,
            query_probs=text_query_probs,
            modality_mask=text_mask,
        )
        image_by_layer, image_available, image_token_weights, image_relevance, image_evolution = self._build_evolution_filter(
            layer_features=layer_features,
            query_logits=query_logits,
            query_mask=image_query_mask,
            query_probs=image_query_probs,
            modality_mask=image_mask,
        )

        num_layers = layer_features.shape[1]
        layer_position = self._layer_position(
            num_layers=num_layers,
            device=layer_features.device,
            dtype=layer_features.dtype,
            projector=self.layer_position_proj,
        )

        text_layers = self.feature_proj(text_by_layer) + layer_position + self.modality_embeddings[0]
        image_layers = self.feature_proj(image_by_layer) + layer_position + self.modality_embeddings[1]
        text_layers = self.layer_encoder(text_layers)
        image_layers = self.layer_encoder(image_layers)

        cross_available = text_available * image_available
        consistency_input = torch.cat(
            [
                text_layers * image_layers,
                0.5 * (text_layers + image_layers),
            ],
            dim=-1,
        )
        conflict_input = torch.cat(
            [
                torch.abs(text_layers - image_layers),
                text_layers - image_layers,
            ],
            dim=-1,
        )
        consistency_layers = self.consistency_encoder(self.consistency_builder(consistency_input))
        conflict_layers = self.conflict_encoder(self.conflict_builder(conflict_input))
        consistency_layers = consistency_layers * cross_available
        conflict_layers = conflict_layers * cross_available

        consistency_strength = torch.sigmoid(self.consistency_strength(consistency_layers))
        conflict_strength = torch.sigmoid(self.conflict_strength(conflict_layers))
        reliability = torch.cat(
            [
                text_relevance,
                image_relevance,
                text_evolution,
                image_evolution,
                consistency_strength,
                conflict_strength,
            ],
            dim=-1,
        )

        consistency_evidence, consistency_weights, consistency_logits = self._route_evidence(
            evidence_layers=consistency_layers,
            query_hidden=query_hidden,
            reliability=reliability,
            available=cross_available,
            router=self.consistency_router,
        )
        conflict_evidence, conflict_weights, conflict_logits = self._route_evidence(
            evidence_layers=conflict_layers,
            query_hidden=query_hidden,
            reliability=reliability,
            available=cross_available,
            router=self.conflict_router,
        )

        reliability_summary = torch.cat(
            [
                (reliability * consistency_weights.unsqueeze(-1)).sum(dim=1),
                (reliability * conflict_weights.unsqueeze(-1)).sum(dim=1),
            ],
            dim=-1,
        )
        reliability_summary = 0.5 * (
            reliability_summary[:, : reliability.shape[-1]] + reliability_summary[:, reliability.shape[-1] :]
        )

        classifier_input = torch.cat(
            [
                consistency_evidence,
                conflict_evidence,
                consistency_evidence * conflict_evidence,
                torch.abs(consistency_evidence - conflict_evidence),
                query_hidden,
                reliability_summary,
            ],
            dim=-1,
        )
        if mixup_perm is not None:
            classifier_input = self._mixup_features(classifier_input, mixup_perm, mixup_lam)

        logits = self.classifier(classifier_input)
        disentangle_loss = F.cosine_similarity(consistency_layers, conflict_layers, dim=-1).pow(2)
        disentangle_loss = (disentangle_loss * cross_available.squeeze(-1)).sum(dim=1) / cross_available.sum(
            dim=1
        ).squeeze(-1).clamp_min(1.0)

        return logits, {
            "layer_weights": {
                "consistency": consistency_weights,
                "conflict": conflict_weights,
            },
            "routing_logits": {
                "consistency": consistency_logits,
                "conflict": conflict_logits,
            },
            "token_weights": {
                "text": text_token_weights,
                "image": image_token_weights,
            },
            "query_masks": {
                "text": text_query_mask,
                "image": image_query_mask,
            },
            "selection_confidence": query_confidence,
            "routing_reliability": reliability,
            "evidence_confidence": torch.cat([consistency_strength, conflict_strength], dim=-1),
            "disentangle_loss": disentangle_loss,
        }


class Ours(nn.Module):
    def __init__(
        self,
        input_dim=None,
        hidden_dim=1024,
        fusion_dim=512,
        dropout=0.1,
        num_heads=8,
        num_layer_blocks=1,
    ):
        super().__init__()
        self.ft_model = None
        self.mixup_enabled = False
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.fusion_dim = fusion_dim
        self.dropout = dropout
        self.num_heads = num_heads
        self.num_layer_blocks = num_layer_blocks
        self.network = None
        if input_dim is not None:
            self._build_network(input_dim)

    def _build_network(self, input_dim):
        self.input_dim = input_dim
        self.network = HierarchicalEvidenceNetwork(
            input_dim=input_dim,
            hidden_dim=self.hidden_dim,
            fusion_dim=self.fusion_dim,
            dropout=self.dropout,
            num_heads=self.num_heads,
            num_layer_blocks=self.num_layer_blocks,
        )

    def _infer_input_dim(self, ft_model):
        config = getattr(ft_model, "config", None)
        if config is None or not (hasattr(config, "text_config") or hasattr(config, "hidden_size")):
            config = ft_model.base_model.model.config
        text_config = getattr(config, "text_config", None)
        if text_config is not None:
            return text_config.hidden_size
        return config.hidden_size

    def train(self, mode=True):
        super().train(mode)
        if self.ft_model is not None:
            self.ft_model.eval()
        return self

    def forward(self, **inputs):
        with torch.no_grad():
            self.ft_model.eval()
            outputs = self.ft_model(**inputs)

        layer_wise_feature = outputs["layer_wise_feature"]
        classifier_dtype = next(self.network.parameters()).dtype
        layer_wise_feature = layer_wise_feature.to(dtype=classifier_dtype)

        mixup_perm = None
        mixup_lam = None
        alpha = None
        if self.training and self.mixup_enabled:
            batch_size = layer_wise_feature.shape[1]
            mixup_perm = torch.randperm(batch_size, device=layer_wise_feature.device)
            alpha = torch.rand((), device=layer_wise_feature.device, dtype=torch.float32) * 0.8 + 0.2
            mixup_lam = torch.distributions.Beta(alpha, alpha).sample().to(dtype=classifier_dtype)

        preds, evidence_outputs = self.network(
            layer_wise_feature=layer_wise_feature,
            image_mask=outputs["image_mask"],
            text_mask=outputs["text_mask"],
            attention_mask=inputs["attention_mask"],
            mixup_perm=mixup_perm,
            mixup_lam=mixup_lam,
        )
        outputs["preds"] = preds
        outputs["layer_weights"] = evidence_outputs["layer_weights"]
        outputs["routing_logits"] = evidence_outputs["routing_logits"]
        outputs["token_weights"] = evidence_outputs["token_weights"]
        outputs["query_masks"] = evidence_outputs["query_masks"]
        outputs["selection_confidence"] = evidence_outputs["selection_confidence"]
        outputs["routing_reliability"] = evidence_outputs["routing_reliability"]
        outputs["evidence_confidence"] = evidence_outputs["evidence_confidence"]
        outputs["disentangle_loss"] = evidence_outputs["disentangle_loss"]
        if mixup_perm is not None:
            outputs["mixup_perm"] = mixup_perm
            outputs["mixup_lambda"] = mixup_lam
            outputs["mixup_alpha"] = alpha
        return outputs

    def set_ft(self, ft_model):
        self.ft_model = ft_model
        self._build_network(self._infer_input_dim(ft_model))
        self.ft_model.eval()
        for param in self.ft_model.parameters():
            param.requires_grad_(False)

    def set_mixup(self, enabled):
        self.mixup_enabled = enabled


def model():
    return Ours()
