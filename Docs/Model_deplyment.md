# ChemStudio Model Deployment Documentation

> **Version:** V1.0
>
> **Model:** FLAN-T5 Base + LoRA (Mechanistic USPTO-31K)
>
> **Deployment Platform:** Modal
>
> **Inference Framework:** FastAPI

---

# Table of Contents

1. Project Overview
2. Overall Architecture
3. Training Pipeline
4. Hugging Face Repository
5. FastAPI Inference Service
6. Modal Deployment
7. Startup Optimization
8. Complete Deployment Workflow
9. Directory Structure
10. Design Decisions
11. Current Limitations
12. Future Improvements

---

# 1. Project Overview

ChemStudio is an AI-powered reaction prediction system designed for chemical reaction prediction using a fine-tuned FLAN-T5 model.

The project follows a lightweight deployment strategy:

- Fine-tune using LoRA
- Store only LoRA adapters on Hugging Face
- Dynamically reconstruct the model during inference
- Deploy as a serverless FastAPI application on Modal

This minimizes storage requirements while keeping deployment simple and reproducible.

---

# 2. Overall Architecture

```mermaid
flowchart LR

A[Reaction Dataset]
-->B[LoRA Fine-tuning]

B
-->C[LoRA Adapter]

C
-->D[Hugging Face Repository]

D
-->E[FastAPI Inference API]

E
-->F[Modal Deployment]

F
-->G[Public HTTPS Endpoint]
```

---

# 3. Training Pipeline

The model training pipeline consists of two separate components.

## Base Model

```
google/flan-t5-base
```

The base model remains untouched.

---

## Fine-Tuning

The model is fine-tuned using

- LoRA
- PEFT
- Mechanistic USPTO-31K dataset

Result

```
Base Model
+
LoRA Adapter
```

Instead of storing a full model checkpoint, only the adapter weights are saved.

Advantages

- Small repository size
- Easy versioning
- Faster uploads
- Easy rollback

---

# 4. Hugging Face Repository

Repository

```
Davyjpr160/flan-t5-mech-uspto-31k-reaction-predictor
```

Repository contains

```
adapter_model.safetensors

adapter_config.json

README.md

tokenizer files
```

It intentionally **does not** contain

- FLAN-T5 Base weights

During inference

```
Download Base Model

↓

Load Adapter

↓

Merge

↓

Inference
```

---

# 5. FastAPI Inference Service

The API exposes three endpoints.

```
GET /
```

Health information

---

```
GET /health
```

Container health

---

```
POST /predict
```

Request

```json
{
    "reactants":"CCO.CCBr",
    "mechanism":"SN2"
}
```

Response

```json
{
    "success":true,
    "prediction":"..."
}
```

---

## Predictor Flow

```mermaid
flowchart TD

A[Request]

-->B[ReactionPredictor]

-->C[Tokenizer]

-->D[Load Base Model]

-->E[Load LoRA]

-->F[Merge LoRA]

-->G[Generate Product]

-->H[Response]
```

---

# 6. Modal Deployment

Deployment platform

```
Modal
```

Reasons

- Serverless
- Auto scaling
- HTTPS
- Zero infrastructure management
- Suitable for ML inference

Deployment command

```bash
modal deploy modal_app.py
```

The application is exposed as an ASGI application.

```
FastAPI

↓

ASGI

↓

Modal Function

↓

HTTPS Endpoint
```

---

# 7. Startup Optimization

Originally

Every new container performed

```text
Container Starts

↓

Download Base Model

↓

Download Adapter

↓

Load Tokenizer

↓

Merge LoRA

↓

Ready
```

Cold start depended on Hugging Face downloads.

---

## Optimization

A build helper was introduced.

```
build.py
```

Its responsibility is

```python
download_models()
```

During image build

- Download tokenizer
- Download FLAN-T5 Base
- Download LoRA adapter

The models become part of the built Modal image.

Startup becomes

```text
Container Starts

↓

Load Local Model

↓

Merge LoRA

↓

Ready
```

No network requests occur during container startup.

---

## Hugging Face Cache

A persistent Modal volume is mounted.

```
/root/.cache/huggingface
```

Benefits

- Reuses downloaded files
- Faster rebuilds
- Reduced bandwidth
- Consistent deployments

---

# 8. Complete Deployment Workflow

```mermaid
flowchart TD

A[Fine Tune Model]

-->B[Generate LoRA Adapter]

-->C[Push Adapter to Hugging Face]

-->D[Modal Image Build]

D

-->E[Install Dependencies]

-->F[Download Base Model]

-->G[Download Adapter]

-->H[Create Image]

H

-->I[Deploy FastAPI]

I

-->J[Container Startup]

J

-->K[Load Cached Model]

K

-->L[Merge LoRA]

L

-->M[Inference Ready]
```

---

# 9. Project Structure

```
chemSTUDIO_API/

│

├── app.py

├── predictor.py

├── build.py

├── modal_app.py

├── requirements.txt

├── Dockerfile

└── README.md
```

Responsibilities

### app.py

FastAPI application

---

### predictor.py

Loads

- tokenizer
- base model
- LoRA adapter

Performs prediction

---

### build.py

Runs during Modal image build.

Downloads

- tokenizer
- base model
- LoRA adapter

---

### modal_app.py

Deployment configuration.

Responsible for

- image
- resources
- cache
- deployment

---

# 10. Design Decisions

## Why LoRA instead of full model?

Advantages

- Smaller repository
- Faster uploads
- Easier updates
- Less storage

---

## Why Modal?

Compared to traditional VPS

Advantages

- Zero DevOps
- Auto scaling
- HTTPS
- Simple deployment
- Built for ML inference

---

## Why FastAPI?

- Lightweight
- Async support
- Swagger UI
- High performance

---

## Why merge LoRA during startup?

```
Base

+

Adapter

↓

Merged Model

↓

Inference
```

Benefits

- Faster inference
- Lower runtime overhead

---

## Why load tokenizer from Base Model?

The tokenizer belongs to

```
google/flan-t5-base
```

Using the base tokenizer avoids unnecessary adapter lookups and keeps preprocessing consistent with the underlying model.

---

## Why build.py?

Separation of responsibilities.

```
Training

↓

Inference

↓

Deployment

↓

Image Build
```

Each stage owns its own logic.

---

# 11. Current Limitations

Current deployment is intentionally simple.

Not implemented

- Redis caching
- Batch inference
- Request queue
- Multi-model routing
- GPU inference
- Monitoring dashboard
- Authentication
- Rate limiting

This keeps the deployment lightweight and easy to maintain.

---

# 12. Future Improvements

## Phase 1 ✅

- LoRA deployment
- FastAPI API
- Modal deployment
- Startup optimization
- Hugging Face cache

---

## Phase 2

- RDKit validation
- Canonicalization
- Structured logging
- Latency metrics
- Better error handling

---

## Phase 3

- PDF Retrieval
- Multi-Agent workflow
- Mechanism explanation
- Confidence scoring

---

## Phase 4

- React Frontend
- User authentication
- Feedback collection
- Continuous model improvement

---

# Deployment Summary

```mermaid
flowchart LR

A[Dataset]

-->B[LoRA Fine-Tuning]

-->C[Hugging Face]

-->D[Modal Build]

-->E[FastAPI]

-->F[Public API]

F

-->G[ChemStudio Frontend]
```

---

# V1 Status

| Component | Status |
|-----------|--------|
| LoRA Fine-Tuning | ✅ |
| Hugging Face Repository | ✅ |
| FastAPI API | ✅ |
| Modal Deployment | ✅ |
| HTTPS Endpoint | ✅ |
| Swagger Documentation | ✅ |
| Startup Optimization | ✅ |
| Model Merge | ✅ |
| Hugging Face Cache | ✅ |

---

**Result**

ChemStudio V1 provides a lightweight, reproducible, and serverless deployment pipeline for serving a fine-tuned FLAN-T5 reaction prediction model. By storing only LoRA adapters on Hugging Face, reconstructing the model during startup, and baking model artifacts into the Modal image, the system achieves a balance between maintainability, deployment simplicity, and inference performance without introducing unnecessary operational complexity.