# Research Methodology

## Research Design

This research investigates deep learning methods for classifying retinal conditions from colour fundus photographs. The methodology consists of dataset curation, image preprocessing, transfer learning, controlled model comparison, and performance evaluation. Particular attention is given to duplicate-related data leakage, class imbalance, and differences between internal validation and external generalisation. The primary task is single-label classification across nine posterior-segment fundus categories, including a healthy reference class.

The experiments use a fixed development split so that model comparisons are performed on the same images. Model selection is based on validation performance. Historical experiments on the original ten-class dataset are treated separately because their task definition and evaluation history differ from those of the current nine-class study.

## Dataset and Class Definition

The study uses the Eye Disease Image Dataset distributed through Mendeley Data under DOI 10.17632/s9bfhswzjb.1. Following the repository's duplicate and source-group audits, the cleaned ten-class collection contains 3,747 images. The primary fundus task excludes 14 Pterygium images because they depict the anterior ocular surface rather than the posterior segment. These images remain archived in the cleaned dataset but are excluded through the class list supplied to the nine-class data loaders.

The resulting cohort contains 3,733 images belonging to Central Serous Chorioretinopathy, Diabetic Retinopathy, Disc Edema, Glaucoma, Healthy, Macular Scar, Myopia, Retinal Detachment, and Retinitis Pigmentosa. The original dataset labels are retained without merging Macular Scar with age-related macular degeneration or introducing Cataract as an additional class.

| Partition | Number of images | Purpose |
| --- | ---: | --- |
| Training | 2,612 | Learning model parameters |
| Validation | 560 | Selecting checkpoints and comparing configurations |
| Internal test | 561 | Evaluation after model selection is frozen |
| Total | 3,733 | Nine-class fundus cohort |

The cleaned cohort is imbalanced. Consequently, overall accuracy is supplemented with metrics that give equal importance to each class.

## Data Integrity and Partitioning

Dataset curation uses the repository's duplicate and source-group audit records to reduce overlap caused by repeated or closely related images. The frozen partitions are reused across experiments rather than regenerated for each architecture. The exact audit procedures and exclusions should be reported alongside the dataset inventory so that the composition of the benchmark can be traced.

Patient identifiers, visit information, and eye laterality are unavailable in the distributed files. The partitions are therefore described as image-level partitions with source-group isolation; patient-level independence cannot be established. The internal test partition was accessed during earlier ten-class experiments. It is excluded from current training and model selection, but it cannot be presented as a previously unseen confirmatory cohort.

## Image Preprocessing

Images are loaded using OpenCV and converted from BGR to RGB. Uninformative dark margins are removed by converting the image to grayscale, identifying pixels with intensity greater than 10, and cropping to their enclosing bounding box. This implementation uses a fixed intensity threshold rather than Otsu thresholding or anatomical segmentation.

The current nine-class configurations enable Contrast Limited Adaptive Histogram Equalisation, or CLAHE. The RGB image is converted to LAB colour space, and CLAHE is applied to its lightness channel with a clip limit of 2.0 and a tile grid of 8 by 8. The processed image is then converted back to RGB. This operation adjusts local contrast; its effect on classification must be established through controlled comparisons.

Images are resized to the input resolution specified for each experiment. The standard comparison uses 224 by 224 pixels, with a separate ConvNeXt-Small experiment at 384 by 384 pixels. Pixel values are normalised using ImageNet channel means of 0.485, 0.456, and 0.406 and standard deviations of 0.229, 0.224, and 0.225.

## Training Data Augmentation

Stochastic augmentation is applied only to training images. The default implemented pipeline includes horizontal and vertical flips, random rotations by multiples of 90 degrees, affine transformations, and mild colour jitter. The affine transformation permits scaling between 0.9 and 1.1, translation within approximately 6.25 percent of the image dimensions, and rotation between minus 15 and plus 15 degrees.

A separate conservative augmentation mode is available. Its use must be identified by the configuration of the corresponding experiment. Validation and test images receive deterministic resizing and normalisation after the configured cropping and contrast enhancement steps.

## Model Development and Comparison

Transfer learning is used to adapt pretrained image encoders to the nine-class task. The current comparison configurations include ConvNeXt-Small, EfficientNet-B3, DenseNet-121, ResNet-50d, Swin-Tiny, Swin-Base, and RETFound variants. Each model produces predictions using a consistent class ordering. These architectures are experimental candidates; their presence in the configuration files does not establish that every planned run has been completed.

RETFound comparisons distinguish a frozen encoder from partial fine-tuning. In the partial fine-tuning configuration, the final four transformer blocks are unfrozen. Architecture-specific settings, including dropout and trainable layers, are recorded in the corresponding configuration files. Any proposed attention module, fusion mechanism, or custom architecture should be described as completed work only when supported by implementation and experiment records.

## Training and Model Selection

The current ConvNeXt-Small 224-pixel reference configuration uses unweighted cross-entropy loss, the AdamW optimiser, a learning rate of 0.00005, weight decay of 0.0001, and a batch size of four. Training is configured for 20 epochs with cosine learning-rate scheduling. Mixed precision is disabled in this reference configuration. Other candidates are documented using their own recorded settings rather than assumed to share every hyperparameter.

The checkpoint with the highest validation macro F1-score is selected. Macro F1 averages the F1-scores of the nine classes with equal weights, helping prevent majority-class performance from dominating model selection. Current training configurations disable test evaluation during development.

The repeated-seed experiment design uses seeds 42, 1337, and 2026 while retaining the same data partitions. These runs measure variability associated with training randomness, including initialisation and sample ordering. They do not measure variation across alternative dataset splits. Aggregate results should be reported only for completed runs.

## Performance Evaluation and Interpretation

The primary selection metric is validation macro F1. Secondary measures include overall accuracy, balanced accuracy, per-class precision, recall, specificity, and F1-score. Confusion matrices are used to identify recurring classification errors. Probability-based measures such as macro ROC AUC and macro average precision provide additional information where class support permits their calculation.

The research protocol specifies confidence intervals and probability-calibration analyses as further evaluation components. Bootstrap intervals, calibration error, Brier score, negative log-likelihood, and risk-coverage analysis should be reported with their actual evaluation settings when those analyses are completed. Quadratic weighted kappa is excluded from the primary analysis because the disease categories have no natural ordinal ordering.

Grad-CAM is available for qualitative examination of image regions associated with predictions. Such visualisations support error analysis but do not independently verify anatomical correctness or establish clinical validity.

## External Evaluation and Reproducibility

The protocol includes external evaluation using RFMiD to investigate performance under a change in data source. External assessment requires an explicit mapping between source labels and RFMiD labels because the datasets do not define identical classification tasks. Unsupported categories must not be assigned substitute labels solely to produce a complete nine-class result. Historical external results should be linked to their originating model and protocol rather than attributed automatically to current candidates.

Experiments are implemented in PyTorch, with preprocessing and augmentation provided by OpenCV and Albumentations. Configuration files preserve class ordering, input resolution, model settings, random seeds, and optimisation parameters. Checkpoints, training histories, and evaluation records provide the basis for tracing reported results to individual runs. The system is evaluated as a research classifier; clinical deployment requires additional independent validation.

## Repository Sources for Final Reconciliation

- [Research Protocol v1.1](RESEARCH_PROTOCOL_V1_1.md)
- [Current preprocessing implementation](../src/data/preprocessing.py)
- [Current dataset implementation](../src/data/dataset.py)
- [ConvNeXt-Small reference configuration](../configs/clean_9class_convnext_small_224.yaml)
- [RETFound partial fine-tuning configuration](../configs/clean_9class_b07b_retfound_partial_ft_224.yaml)
- [Current model comparison records](../outputs/v10_m2_track_a_scoreboard.json)
- [Repeated-seed run records](../outputs/v10_m3_scoreboard.json)
