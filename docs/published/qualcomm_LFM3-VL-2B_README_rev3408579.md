---
library_name: pytorch
license: other
tags:
- llm
- vlm
- generative_ai
- android
pipeline_tag: text-generation

---

![](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/lfm3_vl_2b/web-assets/model_demo.png)

# LFM3-VL-2B: Optimized for Qualcomm Devices

LFM3-VL is a vision-language model from Liquid AI designed for fast, high-quality on-device deployment. It understands text and images for tasks such as visual question answering, image captioning, and optical character recognition.

This is based on the implementation of LFM3-VL-2B found [here](https://huggingface.co/LiquidAI/LFM3-VL-2B).
This repository contains pre-exported model files optimized for Qualcomm® devices. You can use the [Qualcomm® AI Hub Models](https://github.com/qualcomm/ai-hub-models/blob/v0.69.0/src/qai_hub_models/models/lfm3_vl_2b) library to export with custom configurations. More details on model performance across various devices, can be found [here](#performance-summary).

Qualcomm AI Hub Models uses [Qualcomm AI Hub Workbench](https://workbench.aihub.qualcomm.com) to compile, profile, and evaluate this model. [Sign up](https://myaccount.qualcomm.com/signup) to run these models on a hosted Qualcomm® device.

## Deploying LFM3-VL-2B on-device

Follow the [GenieX quickstart](https://geniex.aihub.qualcomm.com/en/get-started/quickstart) to install GenieX and deploy the model on a target device.

## Getting Started
There are two ways to deploy this model on your device:

### Option 1: Download Pre-Exported Models

Below are pre-exported model assets ready for deployment.

| Runtime | Precision | Chipset | SDK Versions | Download |
|---|---|---|---|---|
| GENIEX_LLAMACPP | q4_0 | Universal |  | [Download](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/main/LFM3-VL-2B-QAD-Q4_0.gguf)

For more device-specific assets and performance metrics, visit **[LFM3-VL-2B on Qualcomm® AI Hub](https://aihub.qualcomm.com/models/lfm3_vl_2b)**.


### Option 2: Export with Custom Configurations

Use the [Qualcomm® AI Hub Models](https://github.com/qualcomm/ai-hub-models/blob/v0.69.0/src/qai_hub_models/models/lfm3_vl_2b) Python library to compile and export the model with your own:
- Custom weights (e.g., fine-tuned checkpoints)
- Custom input shapes
- Target device and runtime configurations

This option is ideal if you need to customize the model beyond the default configuration provided here.

See our repository for [LFM3-VL-2B on GitHub](https://github.com/qualcomm/ai-hub-models/blob/v0.69.0/src/qai_hub_models/models/lfm3_vl_2b) for usage instructions.

## Model Details

**Model Type:** Model_use_case.text_generation

**Model Stats:**


## Performance Summary
| Model | Runtime | Precision | Chipset | Context Length | Response Rate (tokens per second)
|---|---|---|---|---|---
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 512 | 53.896462
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 512 | 43.827992
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 512 | 58.312757
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 4096 | 41.17192
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 4096 | 41.269861
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 4096 | 52.588289
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® 8 Elite For Galaxy Mobile | 512 | 53.529295
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® 8 Elite For Galaxy Mobile | 512 | 45.393178
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® 8 Elite For Galaxy Mobile | 512 | 41.564096
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® 8 Elite For Galaxy Mobile | 4096 | 31.686039
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® 8 Elite For Galaxy Mobile | 4096 | 35.943677
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® 8 Elite For Galaxy Mobile | 4096 | 37.421977
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® X2 Elite | 512 | 85.496061
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® X2 Elite | 512 | 58.419933
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® X2 Elite | 512 | 67.568887
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® X2 Elite | 4096 | 73.920159
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® X2 Elite | 4096 | 56.296252
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® X2 Elite | 4096 | 60.010502
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® X Elite | 512 | 67.887474
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® X Elite | 512 | 45.382684
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® X Elite | 512 | 35.445811
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® X Elite | 4096 | 56.777957
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® X Elite | 4096 | 40.60705
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Snapdragon® X Elite | 4096 | 33.300484
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-8275 | 512 | 17.573812
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-8275 | 512 | 7.677702
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-8275 | 512 | 28.458275
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-8275 | 4096 | 8.996012
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-8275 | 4096 | 7.095162
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-8275 | 4096 | 25.398927
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-9075 | 512 | 40.255573
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-9075 | 512 | 18.400184
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-9075 | 512 | 45.037865
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-X7181 | 512 | 67.887474
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-X7181 | 512 | 45.382684
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-X7181 | 512 | 35.445811
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ Q-8750 | 512 | 51.626684
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ Q-8750 | 512 | 45.44696
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ Q-8750 | 512 | 38.978852
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-9075 | 4096 | 33.183945
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-9075 | 4096 | 17.092517
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-9075 | 4096 | 41.416523
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-X7181 | 4096 | 56.777957
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-X7181 | 4096 | 40.60705
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ IQ-X7181 | 4096 | 33.300484
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ Q-8750 | 4096 | 28.361955
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ Q-8750 | 4096 | 35.324933
| LFM3-VL-2B | GENIEX_LLAMACPP | q4_0 | Qualcomm® Dragonwing™ Q-8750 | 4096 | 35.929482

## License
* The license for the original implementation of LFM3-VL-2B can be found
  [here](https://www.liquid.ai/lfm-license).

## References
* [Introducing LFM3: Every Modality for Specialized Intelligence](https://www.liquid.ai/blog/lfm3)
* [Source Model Implementation](https://huggingface.co/LiquidAI/LFM3-VL-2B)

## Community
* Join [our AI Hub Slack community](https://aihub.qualcomm.com/community/slack) to collaborate, post questions and learn more about on-device AI.
* For questions or feedback please [reach out to us](mailto:ai-hub-support@qti.qualcomm.com).

## Usage and Limitations

This model may not be used for or in connection with any of the following applications:

- Accessing essential private and public services and benefits;
- Administration of justice and democratic processes;
- Assessing or recognizing the emotional state of a person;
- Biometric and biometrics-based systems, including categorization of persons based on sensitive characteristics;
- Education and vocational training;
- Employment and workers management;
- Exploitation of the vulnerabilities of persons resulting in harmful behavior;
- General purpose social scoring;
- Law enforcement;
- Management and operation of critical infrastructure;
- Migration, asylum and border control management;
- Predictive policing;
- Real-time remote biometric identification in public spaces;
- Recommender systems of social media platforms;
- Scraping of facial images (from the internet or otherwise); and/or
- Subliminal manipulation
