# Parser and citation migration

Index schema **3** changes ingestion semantics. A closed YAML front matter envelope at the first line is excluded from retrieval, headings, structural flags and Wikilinks. YAML values are not executed or interpreted; the first body heading or filename supplies the title. A UTF-8 BOM and CRLF are supported. An unclosed envelope remains ordinary Markdown, rather than silently discarding the document. Only-metadata documents produce no chunks.

`ParsedDocument.body_start_line` preserves the original one-based line coordinate of the body. Heading spans add that offset; headingless chunks use it as their origin. Raw-document hashes still cover metadata, so metadata edits invalidate incremental snapshots. Chunk block assembly retains the original number of line breaks. Citation labels are allocated after deduplication/context filtering and bind to immutable source path, heading, chunk ID and original line range. Unknown model labels are reported separately. A citation proves that the label resolves, not that every claim is entailed.

Schema-2 vector collections and incremental manifests must not be reused. Startup reports the compatibility mismatch. In **Admin / Setup**, review the Vault and runtime location, then explicitly rebuild. For CLI:

```bash
python -m pinakes.cli update --vault /absolute/path/to/vault --rebuild
```

Back up the existing runtime state first. Never delete source notes. For the low-level scan/index workflow, regenerate chunks from the source Vault before rebuilding the selected collection; an old JSON export does not acquire new parsing semantics just by being re-indexed. Historical chunk IDs and scores are not included; a clean-root branch does not migrate old runtime data automatically.

Citation ranges identify an enclosing original source span. Compression/focused context may show only part of that span, and very long single lines may be split without character-column offsets. Open the original document to inspect the full span. Existing documents that have prose before their first heading may omit that preamble from heading-based chunks; this is a known ingestion limitation.
