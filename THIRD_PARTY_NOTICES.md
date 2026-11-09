# Third-party dependencies and model references

Pinakes AI's project license covers the original code and documentation distributed in this tree. It does not replace the licenses of separately installed libraries, model weights, runtimes or their bundled components. No model weights, upstream training datasets or YAGO dumps are bundled in this Git repository.

The following directly used project/model license declarations were checked for the publication preparation on 2026-11-09. Installed package metadata is an additional version-specific record; this table is not an exhaustive license inventory for a redistributed Docker image.

| Component | Declared license / reference |
| --- | --- |
| markdown-it-py | MIT; [upstream](https://github.com/executablebooks/markdown-it-py) and installed distribution metadata |
| Sentence Transformers | Apache-2.0; [license](https://github.com/huggingface/sentence-transformers/blob/master/LICENSE) |
| Transformers | Apache-2.0; [license](https://github.com/huggingface/transformers/blob/main/LICENSE) |
| Chroma | Apache-2.0; [license](https://github.com/chroma-core/chroma/blob/main/LICENSE) |
| rank-bm25 | Apache-2.0; [license](https://github.com/dorianbrown/rank_bm25/blob/master/LICENSE) |
| Streamlit | Apache-2.0; [license](https://github.com/streamlit/streamlit/blob/develop/LICENSE) |
| PyTorch | PyTorch and bundled component terms; [upstream license and notices](https://github.com/pytorch/pytorch/blob/main/LICENSE). The installed 2.13.0 distribution records Apache/BSD/MIT/BSL and LLVM-exception component terms; retain its own distribution notices. |
| pytest (development only) | MIT; [upstream](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |
| Ollama (separate runtime) | Separately installed host runtime; [upstream](https://github.com/ollama/ollama). Its model downloads have their own terms. |
| all-MiniLM-L6-v2 | Apache-2.0 model-card declaration; [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| ms-marco-MiniLM-L6-v2 CrossEncoder | Apache-2.0 model-card declaration; [model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) |
| Qwen3.5-4B | Apache-2.0 model-card declaration; [model card](https://huggingface.co/Qwen/Qwen3.5-4B). Record the resolved Ollama digest when benchmarking; a tag is not an immutable weight identity. |

Source-only installation downloads dependencies rather than relicensing them. If distributing a prebuilt environment, image or offline bundle, preserve the actual installed distributions' license/NOTICE files and generate an inventory for that exact artifact, including transitive/system packages. Other models selectable through the generic benchmark CLI are not bundled or automatically licensed by Pinakes; their terms must be checked when selected.

The maintainer has confirmed that the project's Fake Vault and historical evaluation data were constructed as synthetic test data. Fictional people, project records and model answers derived from those fixtures are not represented as real laboratory records. No confidentiality claim is inferred merely from those fictional identities.
