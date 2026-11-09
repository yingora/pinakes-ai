# Three-minute research demo

Use the bundled fictional Aurora Vault. Prepare cached embedding/reranker assets and host Ollama `qwen3.5:4b`, select **Demo** in Admin, save a separate writable runtime directory, and explicitly build the index. Show the system architecture in the README before asking questions.

1. **Identity and citations** — ask “Who owns the Aurora project?” Inspect `Aurora Project.md`, original lines 7–12. The intended evidence names Mira Chen as the fictional owner and Leo Martin as the operator. Source ranges should exclude YAML metadata. A prior local smoke returned the correct owner; generated wording may vary.
2. **A documented negative result** — ask “Why was the twelve-angle trial rejected?” Inspect the Decision record, lines 13–18: the fictional record says reference frames were missing, so the remaining measurements did not support a complete comparison. This expected evidence is a fixture, not a new measured model score.
3. **Evidence discipline** — ask “What is the Aurora camera serial number?” The fictional notes do not provide it. A prior local smoke correctly abstained. Explain that valid citation identifiers alone do not prove that every generated statement follows from its source.

For an engineering walkthrough, show the front matter/citation regression tests, the schema-3 rebuild guard, and the successful Windows/Linux Python CI matrix. For a research walkthrough, compare historical chunk-level and rendered-context target recall in [research results](RESEARCH-RESULTS.md); these are different metrics from different stages, not interchangeable quality scores.

Do not use an actual lab Vault for the public demo. The displayed names, equipment scenario and experiment record here are fictional.
