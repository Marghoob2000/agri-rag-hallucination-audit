# Data

## `qa_dataset.json`

The benchmark used in the thesis: 1,002 question–answer pairs generated from the source corpus by `scripts/generate_qa_dataset.py` with `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (temperature 0, four pairs per chunk, up to 400 chunks, seed 42). The script targets 1,000 pairs, but the last chunk batch is not trimmed, which gives 1,002.

Each record has a `question`, an `answer` (the reference answer), a `source_chunk` naming the document it came from, and a `task_type`. The pairs are machine-generated. They are not expert-annotated, and they carry no hallucination labels.

## Source corpus (not included)

The retrieval corpus is a folder called `Dataset2/` with two subfolders: `files/` (plain-text notes) and `outputs/` (PDF papers, extension bulletins and books on cotton agronomy, nutrients and irrigation). Most of these documents are published by third parties under their own copyright, so they are not redistributed here. To rerun the pipelines, collect the documents yourself and arrange them in the same layout:

```
Dataset2/
├── files/     # .txt
└── outputs/   # .pdf
```

The manifest below lists every file used in the thesis runs, so that a rebuilt corpus can be checked against the original. The checksum is the first 16 hex digits of the file's SHA-256. The title is the PDF's embedded metadata title, where it has one.

| File | Size (KB) | Pages | Embedded title | SHA-256 (prefix) |
|---|---:|---:|---|---|
| `Dataset2/files/Ph.txt` | 4 |  |  | `a67a8eecbaed47c3` |
| `Dataset2/files/growth.txt` | 26 |  |  | `1169d51cca156aef` |
| `Dataset2/files/high_nitro.txt` | 5 |  |  | `faae8e36cdc49973` |
| `Dataset2/files/high_phos.txt` | 3 |  |  | `61210e9ea28c16a9` |
| `Dataset2/files/irrigaton2.txt` | 43 |  |  | `76bb1b64af711dc5` |
| `Dataset2/files/low_nitro.txt` | 4 |  |  | `a952e3a879d47b5c` |
| `Dataset2/files/low_phos.txt` | 13 |  |  | `b678bc125e7c1251` |
| `Dataset2/files/potash.txt` | 18 |  |  | `5f2b2ecb6ea3c02a` |
| `Dataset2/outputs/03s-10.pdf` | 643 | 9 | 03s-10 06_Gospodinova cotton.indd | `e4d3533c3289e5b6` |
| `Dataset2/outputs/11.IBSNitrogenreview.pdf` | 766 | 15 | Int. J. Biosci. | `1cc3171c352542b8` |
| `Dataset2/outputs/12368841.pdf` | 7460 | 213 |  | `80d9a8797b041c8a` |
| `Dataset2/outputs/89.pdf` | 79 | 5 | Microsoft Word - J1 - 635 revised | `7d6560f6e10141ef` |
| `Dataset2/outputs/Agronomy Journal - 2024 - Kommineni - Effects of potassium application on growth  yield  and quality of dryland cotton.pdf` | 406 | 9 | Effects of potassium application on growth, yield, and quality of dryl | `2236a42deeb27e0b` |
| `Dataset2/outputs/Fertilizer Role in Sustainable Cotton Production.pdf` | 258 | 11 |  | `a09f3937d76ac3fc` |
| `Dataset2/outputs/Integrated-Crop-Management.pdf` | 128 |  |  | `85cf5b43412958b4` |
| `Dataset2/outputs/PdfA Book Final.pdf` | 34410 | 68 | PCPA Book Final.cdr | `40708d034b09e447` |
| `Dataset2/outputs/Pdfistan's_cotton_industry_(IA_pakistanscottoni296petg).pdf` | 1285 | 30 | Pakistan's cotton industry | `a0159b742eb13315` |
| `Dataset2/outputs/Stress-Physiology-in-Cotton.pdf` | 5913 | 175 | Stress Physiology in Cotton | `85520e06a29a4102` |
| `Dataset2/outputs/Temp1.pdf` | 7844 | 32 |  | `05b9d6fc7ab04425` |
| `Dataset2/outputs/Temp10.pdf` | 469 | 10 | Cotton Physiology | `25579f6e69a525fe` |
| `Dataset2/outputs/Temp2.pdf` | 2113 | 17 | High day and night temperature impact on cotton yield and quality—curr | `2bc1388da3e07a19` |
| `Dataset2/outputs/Temp3.pdf` | 2225 | 4 | Cotton Physiology Today | `40c26e0de9dd021d` |
| `Dataset2/outputs/Temp4.pdf` | 6733 | 16 | Cotton Growth and Development | `56df503364ff899a` |
| `Dataset2/outputs/Temp7.pdf` | 1940 | 5 | Advancing Cotton EducationGrowth and Development of a Cotton Plant | `03df52dc1c006b00` |
| `Dataset2/outputs/Temp8.pdf` | 521 | 7 |  | `f3121144541c1281` |
| `Dataset2/outputs/Temp9.pdf` | 627 | 18 |  | `0865a430bcd91912` |
| `Dataset2/outputs/UGA-Ext.-Pub.-Cotton-Growth-Development-2004.pdf` | 6733 | 16 | Cotton Growth and Development | `56df503364ff899a` |
| `Dataset2/outputs/W35-Sustainable Cotton Production.pdf` | 379 | 48 | Microsoft Word - A35.DOC | `5efd045ce09a238f` |
| `Dataset2/outputs/Water Management for Efficient Use of Irrigation Water and Optimum Crop Production.pdf` | 1237 | 52 | OPTIMUM UTILIZATION OF WATER RESOURCES UNDER SHALLOW WATER TABLE CONDI | `3b06317e5bd4ddb6` |
| `Dataset2/outputs/irrigation1.pdf` | 998 | 70 |  | `af65a04c3824e82b` |
| `Dataset2/outputs/irrigation2.pdf` | 852 | 3 |  | `8a04518e11d81c3b` |
| `Dataset2/outputs/irrigation3.pdf` | 2473 | 15 | Assessing cotton irrigation scheduling strategies under rotational del | `9b718efa92a2f372` |
| `Dataset2/outputs/s41598-019-43563-2.pdf` | 1758 | 10 | Early maturing Bt cotton requires more potassium fertilizer under wate | `affcd3ff6a2b245d` |
| `Dataset2/outputs/s41598-024-70224-w.pdf` | 1354 | 8 | Phosphorus High-rate application through band placement improved cotto | `98d289ba7ad390ff` |
| `Dataset2/outputs/tanver.pdf` | 229 | 8 | GROWTH YIELD AND YIELD COMPONENTS OF COTTON AS INFLUENCED BY NPK AND F | `a1eb4312faa9f8cf` |
| `Dataset2/outputs/temp 6.pdf` | 453 | 4 |  | `231068c9b2cf8d50` |
| `Dataset2/outputs/temp5.pdf` | 559 | 7 | ESTIMATION OF TOTAL FACTOR PRODUCTIVITY GROWTH IN AGRICULTURE SECTOR I | `6f5d46aa37161bce` |

`Temp4.pdf` and `UGA-Ext.-Pub.-Cotton-Growth-Development-2004.pdf` are byte-identical copies of the same document, so its chunks are indexed twice. That duplication was part of the original runs.
