# Documentation Pages

Build with Sphinx.
The assumption of the default setup is that Markdown will be used in all locations.
This package is set up to use [MyST Parser](https://myst-parser.readthedocs.io/en/latest/index.html), which provides a Markdown equivalent of reStructuredText syntax.

## External link checking
Sphinx can automatically check for any broken external links in your documentation using requests.

1. Run `make linkcheck` from this directory (`/docs/`)
2. The results will be displayed and saved to `/docs/output.txt`

## Generating Documentation
You need to `pip install` the dev requirements:
```bash
pip install -e ".[dev]"
```
To update the documentation, from the root directory, run:
```bash
make sphinx
```
This will automatically regenerate the API documentation using `sphinx-apidoc`.
The rendered documentation will be stored in the `/docs/` directory.
The GitHub Pages site sits on the `gh-pages` branch.

To push the documentation changes to the `gh-pages` branch:
```bash
make ghpages && git push origin gh-pages
```
