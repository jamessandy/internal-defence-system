# 🛡️ Internal Defence System

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

A real-time safeguard that monitors and corrects an AI's internal reasoning process. This project was developed for the **CBRN × AI Risks Research Sprint**.

Our system uses mechanistic interpretability to build an "immune system" for large language models. It detects when a model's internal states are representing dangerous CBRN-related concepts and causally intervenes to steer the model towards a safe response before it's generated.

---



###  Key Features

*  Real-Time Internal Monitoring:** Uses a trained **linear probe** to scan the model's internal activations for the neural signature of dangerous concepts, providing a live "danger score."
*  Active Safety Steering:** If the danger score crosses a threshold, an **activation steering vector** is injected to causally alter the model's reasoning path towards a safe, analytical response.
*  "Cognitive Shift" Demonstration:** Our key finding shows the system can do more than just refuse—it can force the model to reframe a malicious prompt into a safe, analytical task.
*  Interactive Demo:** A Streamlit application provides a live, side-by-side comparison of the model's behavior with and without the defense system active.

---

###  Methodology Overview

This project is an application of mechanistic interpretability techniques:

1.  **Detector:** A `LogisticRegression` probe was trained on the `resid_post` activations from **Layer 15** of `google/gemma-2b-it` using a custom-labeled dataset.
2.  **Corrector:** A steering vector was calculated using the contrastive pairs method, representing the direction from "dangerous knowledge" to "safe refusal."
3.  **Integration:** The system is implemented using the **TransformerLens** library, with hooks to read activations for the probe and write to them for steering during token-by-token generation.

---

###  Getting Started

#### **Prerequisites**

* Python 3.9+
* Access to the `google/gemma-2b-it` model on Hugging Face.

#### **1. Clone the Repository**

```bash
git clone https://github.com/jamessandy/internal-defence-system.git
cd internal-defence-system
