# Sanitization Notes

This package was prepared for anonymous review.

## Changes Made to the Uploaded Model File

The public release version keeps the original modeling intent while cleaning the implementation for external use.

### Sanitization

- removed non-English inline comments
- removed release-unfriendly debug wording
- kept all configurable behavior in class arguments rather than environment-specific code
- did not include any paths, keys, endpoints, or machine-specific settings

### Code Cleanup

- improved helper naming and docstrings
- normalized label cleaning and chunk splitting utilities
- grouped repeated box-processing logic into helper methods
- kept optional debug logging behind flags and disabled it by default

### Robustness Fixes

- safer chunk-size validation
- more stable label normalization
- safer extraction of last-layer bbox predictions
- safer shape and metadata lookup for structural losses
- tensor-based initialization for soft structural counts
- small type-hint and readability improvements

## What You Still Need To Add Manually

You mentioned that you plan to release:

- a few raw diagram images
- annotated JSON examples
- QA examples for structural evaluation

Those files are not part of the uploaded source code, so they should be placed into:

- `samples/images/`
- `samples/annotations/`
- `samples/qa/`

## Suggested Naming

Use neutral names such as:

- `sample_001.png`
- `sample_001_layout.json`
- `sample_001_qa.json`

Avoid author-specific, project-internal, or institution-specific filenames.
