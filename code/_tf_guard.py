# -*- coding: utf-8 -*-
"""Environment bootstrap: suppress broken TensorFlow loading chain.

On this machine, Metal plugins in tensorflow-plugins under site-packages conflict
with main TensorFlow symbols. Importing umap or bertopic triggers cascading TF
imports and throws NotFoundError. This pipeline does not use TensorFlow; setting
None placeholders in sys.modules makes subsequent `import tensorflow` throw
ImportError, prompting higher-level libraries to skip the TF optional branches
without altering global environment state.

This module must be imported before umap / bertopic / sentence_transformers.
"""
import sys

# spacy: local version conflicts with pydantic (StringConstraints() takes no arguments).
# bertopic treats spacy as optional; masking it falls back to the non-spacy path.
for _name in ("tensorflow", "tensorflow.python", "keras", "spacy"):
    sys.modules.setdefault(_name, None)
