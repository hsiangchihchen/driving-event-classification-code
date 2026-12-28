"""Classify safety-relevant driving events in simulator logs.

The package follows the order of the study: read the logs, build and label
eight-second windows (``preprocessing``), describe each window with engineered
statistics or MantisV2 embeddings (``features``), train the classifiers
(``models``) and compare them (``evaluation``).
"""
