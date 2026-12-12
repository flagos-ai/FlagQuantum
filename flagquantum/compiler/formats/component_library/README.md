# Component library interchange

`library.py` owns the serialized library model and its codecs. `discovery.py`
finds entries and ordered occurrences, `resolution.py` resolves them through an
explicit factory mapping, and `export.py` converts verified Core programs back
to library entries. The argument, register, and control codecs share this folder.

Wire identifiers remain the published identifiers. Component construction and
resource analysis stay with their Compiler owners. Existing imports for the
library model, resolver, and exporter forward to this package.
