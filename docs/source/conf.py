"""Configuration file for the Sphinx documentation builder."""

import importlib.metadata as metadata
import os
import sys

sys.path.insert(0, os.path.abspath("../../src"))

# -- Project information --------------------------------------------------------------------------

project = "fantrax_nba_assistant"
copyright = "MIT License"
author = "Joseph Cobb"
release = metadata.version("fantrax_nba_assistant")

# -- General configuration ------------------------------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.todo",
    "sphinx.ext.coverage",
    "sphinx.ext.imgmath",
    "sphinx.ext.viewcode",
    "sphinx.ext.githubpages",
    "sphinx.ext.napoleon",
    "myst_parser",
]

templates_path = ["_templates"]
source_suffix = [".rst", ".md"]
master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- Options for HTML output ----------------------------------------------------------------------

html_theme = "furo"
html_title = "fantrax_nba_assistant"
html_static_path = ["_static"]

# -- Options for HTMLHelp output ------------------------------------------------------------------

htmlhelp_basename = "fantrax_nba_assistantdoc"

# -- Options for LaTeX output ---------------------------------------------------------------------

latex_elements = {}
latex_documents = [
    (
        "latex_index",
        "fantrax_nba_assistant.tex",
        "fantrax_nba_assistant Documentation",
        "Joseph Cobb",
        "manual",
    )
]
latex_logo = ""
latex_show_pagerefs = True
latex_domain_indices = False

# -- Options for manual page output ---------------------------------------------------------------

man_pages = [(master_doc, "fantrax_nba_assistant", "fantrax_nba_assistant Documentation", [author], 1)]

# -- Options for Texinfo output -------------------------------------------------------------------

texinfo_documents = [
    (
        master_doc,
        "fantrax_nba_assistant",
        "fantrax_nba_assistant Documentation",
        author,
        "fantrax_nba_assistant",
        "Fantrax Fantasy Basketball (NBA) points-league lineup scanner and injury alert assistant.",
        "Miscellaneous",
    )
]

# -- Extension configuration ----------------------------------------------------------------------

todo_include_todos = True
myst_heading_anchors = 3
