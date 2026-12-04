# Attribution

The files in `plain/` and `table_aware/` derive from FinanceBench, which its
Hugging Face dataset card licenses **CC BY-NC 4.0**, so they carry its
attribution:

```text
FinanceBench: A New Benchmark for Financial Question Answering, Islam,
Kannappan, Kiela, Qian, Scherrer, and Vidgen, 2023, Patronus AI.
https://arxiv.org/abs/2311.11944
```

Each folder holds four kinds of derived file:
- `chunks.parquet`: the text of the 84 open-sample filings, converted with
  Docling (table structure on, OCR off) and split into 1,200-character chunks.
- `collection/`: those chunks embedded with `BAAI/bge-small-en-v1.5`.
- `qrels.json`: FinanceBench question ids mapped to the chunks that lie on
  their annotated evidence pages.
- `manifest.json`: provenance.

No question or answer text is included. The source PDFs are not included.
Use is limited to non-commercial purposes under the licence terms.
