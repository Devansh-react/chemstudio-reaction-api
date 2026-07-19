---
title: ChemStudio Reaction API
emoji: 🧪
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# ChemStudio Reaction API

FastAPI backend serving a fine-tuned Flan-T5 + LoRA model for chemical reaction prediction.

## Endpoint

POST `/predict`

Example request:

```json
{
  "reactants": "CCO.CCBr",
  "mechanism": "SN2"
}
```