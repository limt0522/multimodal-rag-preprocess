# Multimodal RAG Data Preprocessing

## 1. Project Introduction

This project implements a complete data preprocessing pipeline for a multimodal Retrieval-Augmented Generation (RAG) knowledge base.

The project focuses on data cleaning, data integration, data transformation, data reduction, and data validation.

The processed data includes product manuals, images, and question-answer (QA) datasets.

## 2. Project Pipeline

The preprocessing pipeline consists of ten stages:

1. Raw Data Inventory
2. Text Cleaning
3. Image Cleaning
4. Image-Text Mapping
5. Mapping Validation and Dataset Integration
6. Document Chunking
7. QA Data Cleaning
8. Multimodal Data Assembly
9. Data Reduction
10. Data Transformation and Final Data Validation

The pipeline is implemented using 12 Python scripts, including supplementary scripts for data integration and final validation.

## 3. Project Structure

```text
multimodal-rag-preprocess/
├── src/
│   ├── step1_inventory.py
│   ├── step2_text_cleaning.py
│   ├── step3_image_cleaning.py
│   ├── step4_image_text_mapping.py
│   ├── step5_dataset_integration.py
│   ├── step5b_data_integration.py
│   ├── step6_document_chunking.py
│   ├── step7_qa_cleaning.py
│   ├── step8_multimodal_assembly.py
│   ├── step9_data_reduction.py
│   ├── step10_data_transformation.py
│   └── step10_final_validation.py
├── .gitignore
├── README.md
└── 260493013-李梦彤-数据科学与工程结课论文.docx
```

## 4. Experimental Results

| Metric | Result |
|---|---:|
| Manuals processed | 21 |
| Paragraph records | 79 |
| Text chunks before reduction | 2276 |
| Text chunks after reduction | 2268 |
| Image metadata records | 2608 |
| Image references | 793 |
| Unique image IDs referenced | 787 |
| Chunks with images | 154 |
| QA records before reduction | 400 |
| QA records after reduction | 340 |
| Final validation | Passed |

## 5. Technologies

- Python
- Pandas
- NumPy
- Pillow
- JSONL
- Multimodal Data Processing

## 6. Research Paper

The project research paper is included in the repository root directory:

`260493013-李梦彤-数据科学与工程结课论文.docx`

## 7. Validation

The final validation reported:

- Empty text chunks: 0
- Duplicate chunk IDs: 0
- Missing image files: 0
- Image reference errors: 0
- Empty QA questions: 0
- Empty QA answers: 0

Final validation status: Passed.

## 8. Notes

The repository focuses on the preprocessing pipeline and its experimental results. Original manuals and image datasets are not included unless redistribution permissions are available.
