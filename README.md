# SciLHC Anonymous Artifact

This repository is the anonymous artifact package for **SciLHC: Unified and Traceable Scientific Knowledge Representation from Diagrams via Primitive-Grounded Layout Hierarchies**.

## Overview

This release provides the core training-side model code used for the structural component of the method, together with a recommended folder layout for a small anonymous review package.

The main code file implements a GroundingDINO-based detector with two optional hierarchy-aware structural losses:

- **Parent-child containment loss** (`loss1`)
- **Group-children consistency loss** (`loss2`)

The repository is sanitized for anonymous review:

- no hard-coded paths
- no private endpoints or credentials
- no environment-specific filenames in code logic
- concise English comments
- optional debug logging disabled by default

## Package Layout

```text
scilhc_anonymous_release/
├── README.md
├── ARTIFACT_AVAILABILITY_AND_ANONYMITY.txt
├── SANITIZATION_NOTES.md
├── models/
│   └── grounding_dino_structural_losses.py
└── samples/
    ├── README.md
    ├── annotations/
    ├── images/
    └── qa/
```

## File Description

### `models/grounding_dino_structural_losses.py`
Anonymous release version of the modified model file.

It keeps the MMDetection-compatible entry point `GroundingDINO` and adds two optional structural losses:

- `loss1`: penalizes predicted child boxes that cross their matched parent boundary
- `loss2`: encourages a matched group box to contain at least two matched child boxes

The file is intended to be dropped into a customized MMDetection codebase and referenced from the training config.

### `samples/images/`
A small set of anonymized raw diagram images for review.

### `samples/annotations/`
A small set of annotated JSON examples corresponding to the released sample images.

Recommended contents include:

- primitive- or layout-level annotations
- hierarchy annotations
- node or region metadata
- any JSON fields required by your training or evaluation pipeline

### `samples/qa/`
A small set of QA examples used to test structural or hierarchy-aware reasoning.

Recommended contents include:

- question text
- short answer string
- optional evidence span or node reference
- optional task type label

## Important Data Note

This artifact intentionally releases **partial sample data only**.

The anonymous review package should contain only a small subset of anonymized examples that is sufficient for reviewers to inspect:

- the input diagram format
- the annotation schema
- the expected JSON structure
- the QA example format

It does **not** claim to be the full benchmark or the full training corpus.

## Expected Training Metadata

The structural losses assume that each training sample provides hierarchy metadata through `data_sample.metainfo["struct_rel"]` (or an equivalent `data_sample.struct_rel` field).

Typical expected fields are:

- `group_children_idx`
- `edges_idx`
- `img_shape` or `ori_shape`

The exact preprocessing pipeline is not hard-coded in this release and should be configured by the user in their own data pipeline.

## Minimal Integration

A typical integration pattern is:

1. place `grounding_dino_structural_losses.py` inside your customized MMDetection model package
2. import the module through your config or custom imports
3. instantiate `GroundingDINO`
4. set `loss_type` to one of:
   - `"loss1"`
   - `"loss2"`
   - `"loss1+loss2"`
5. tune the following weights in your own config if needed:
   - `loss_parent_child_weight`
   - `loss_parent_child_weight_max`
   - `loss_parent_child_floor`
   - `loss_group_children_weight`
   - `loss_group_children_weight_max`
   - `loss_group_children_floor`
   - `loss_group_children_alpha`

## What Is Not Included

This anonymous package does not include:

- private training infrastructure
- absolute filesystem paths
- service credentials or API keys
- model-serving endpoints
- unreleased full benchmark data
- pretrained checkpoints unless you choose to add anonymous weights separately

## Recommended Review Release Checklist

Before uploading your anonymous repository, confirm that:

- repository name and owner do not reveal identity
- commit history does not expose names or email addresses
- sample data are anonymized
- no hidden metadata reveals institution or author identity
- no links point to non-anonymous personal or lab pages
- the artifact link is active by the paper deadline

